"""Rows of arm goals close together in GOLEM's sim: a goal every PERIOD_S on /grasp_frame_target, STEP_M apart, out and back along a line, each sent
without waiting for the one before (GOLEM #244: a newer goal replaces the running one). run.sh, PART=rows; scored by rows_score.py. A
test of the interface golem_skills' denser planned moves use, not a part of the gate.

    python3 rows.py --out /out                       in GOLEM's ros container, beside the bringup (run.sh)

A row (ROWS): both hands to its start ('prep'), then ROW_S of goals for one hand or both, standing or walking (whole-body controllers only),
then the last goal is given LAST_S to be reached. In the row "cancel" the newest goal is canceled after CANCEL_AFTER_S and nothing more is
sent. Before the first row the robot stands STAND_S (golem_control's IMU tilt check needs 5 s). $ROWS: some of the rows by name, ";"
between them, or none: only the standing. $ROWS_TIMES (default 1): all of it so many times, for what grows with the number of goals. rows.json: per row its goals (index, sent, answered: s of sim time; accepted, outcome, message, target x of the moving hand), the
hands' measured grasp frames (t, left x y z, right x y z; pelvis frame), and the arm node's threads and memory every second."""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, "/home/code/tests/sim")
sys.path.insert(0, "/home/code/tests/g1")

PERIOD_S, STEP_M, REACH_M = 0.07, 0.02, 0.28   # 14 goals a second at 0.29 m/s, out and back
ROW_S, START_S, LAST_S, REST_S, CANCEL_AFTER_S, STOP_S = 30.0, 10.0, 5.0, 2.0, 5.0, 3.0
STAND_S = 10.0
WALK = 0.3
# 'prep' (golem_skills' H12_LMG_PREP): grasp frames in the pelvis frame, x y z qx qy qz qw. A row goes ahead from here along x
PREP = {"left": (0.25, 0.281, 0.18, 0.1644, 0.0012, -0.0275, 0.986), "right": (0.25, -0.281, 0.18, -0.1644, 0.0011, 0.0277, 0.986)}
# name, the hands that move, walking, canceled
ROWS = (("one hand, standing", ("right",), False, False), ("both hands, standing", ("left", "right"), False, False),
        ("one hand, walking", ("right",), True, False), ("both hands, walking", ("left", "right"), True, False),
        ("cancel", ("left", "right"), False, True))
NODES = ("whole_body_control_node", "marl_deploy_node", "upper_control_node")


def ahead(k: int) -> float:
    """How far ahead of the start the k-th goal is (m): out and back, STEP_M a goal."""
    n = int(round(REACH_M / STEP_M))
    return STEP_M * (n - abs(k % (2 * n) - n))


def arm_node() -> int | None:
    """The process that serves /grasp_frame_target."""
    for name in NODES:
        found = subprocess.run(["pgrep", "-f", f"lib/[a-z_]+/{name}"], capture_output=True, text=True).stdout.split()
        if found:
            return int(found[0])
    return None


def usage(pid: int) -> tuple:
    """(threads, resident MB) of a process and its children."""
    pids, threads, kb = [pid], 0, 0
    pids += [int(p) for p in subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split()]
    for p in pids:
        try:
            text = open(f"/proc/{p}/status").read()
        except OSError:
            continue
        value = {line.split(":")[0]: line.split()[1] for line in text.splitlines() if line.startswith(("Threads", "VmRSS"))}
        threads, kb = threads + int(value.get("Threads", 0)), kb + int(value.get("VmRSS", 0))
    return threads, kb / 1024


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import test_sim_bringup as bringup_test   # GOLEM's test helpers, mounted read-only
    import test_sim_stack as stack_test
    from custom_ros_messages.action import GraspFrameTarget
    from geometry_msgs.msg import PoseStamped, Twist
    from rclpy.action import ActionClient
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String

    from evals.deploy.golem import controllers
    names, split = controllers.chosen(), os.environ.get("CONTROLLER") == "split"
    d = stack_test.Driver(a.out)
    d.name = "lmg_evals"
    cmd_pub = d.node.create_publisher(Twist, "/cmd_vel", 10)
    grasp = ActionClient(d.node, GraspFrameTarget, "/grasp_frame_target")
    states, rows, hands = [], [], []

    def on_state(m):
        if not states or states[-1] != m.data:
            states.append(m.data)
            d.mark("node_state", state=m.data)
    d.node.create_subscription(String, names["state"], on_state, QoSProfile(
        depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    latest = {}

    def on_pose(arm, m):
        latest[arm] = (m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec, m.pose.position.x, m.pose.position.y, m.pose.position.z)
        if len(latest) == 2 and arm == "right":
            hands.append([latest["left"][0], *latest["left"][1:], *latest["right"][1:]])
    for arm in ("left", "right"):
        d.node.create_subscription(PoseStamped, f"/{arm}_grasp_frame_pose", lambda m, arm=arm: on_pose(arm, m), 50)

    def goal(arms, dx, timeout):
        g = GraspFrameTarget.Goal()
        for arm in arms:
            p, target = PREP[arm], PoseStamped()
            target.header.frame_id = "pelvis"
            target.pose.position.x, target.pose.position.y, target.pose.position.z = p[0] + dx, p[1], p[2]
            o = target.pose.orientation
            o.x, o.y, o.z, o.w = p[3:]
            setattr(g, arm, target)
        g.timeout.sec, g.timeout.nanosec = int(timeout), int(round((timeout % 1.0) * 1e9))
        return g

    def send(row, k, arms, dx, timeout):
        """Send a goal and keep what becomes of it, without waiting."""
        kept = {"k": k, "x": PREP[arms[0]][0] + dx, "sent": d._sim(), "answered": None, "accepted": None, "outcome": None, "message": ""}
        row["goals"].append(kept)

        def on_result(f):
            r = f.result().result
            kept.update(answered=d._sim(), outcome=int(r.outcome), message=r.message[:160])

        def on_handle(f):
            handle = f.result()
            kept["accepted"] = bool(handle.accepted)
            row["handle"] = handle
            if handle.accepted:
                handle.get_result_async().add_done_callback(on_result)
        grasp.send_goal_async(goal(arms, dx, timeout)).add_done_callback(on_handle)
        return kept

    def save():
        with open(os.path.join(a.out, "rows.json"), "w") as f:
            json.dump({"rows": [{k: v for k, v in r.items() if k != "handle"} for r in rows], "hands": hands, "period_s": PERIOD_S,
                       "step_m": STEP_M, "reach_m": REACH_M}, f)

    try:
        d.mark("drive_start")
        if not d.wait_band_released(timeout=300.0, refusals=bringup_test.LAUNCH_REFUSALS, confirm=True, confirm_service=names["confirm"]):
            d.mark("not_engaged")
            return 1
        if not grasp.wait_for_server(timeout_sec=60.0):
            d.mark("no_grasp_server")
            return 1
        d.spin_for(STAND_S)
        pid = arm_node()
        d.mark("rows_start", node_pid=pid)
        wanted = os.environ.get("ROWS")
        times = int(os.environ.get("ROWS_TIMES") or 1)
        for turn, (name, arms, walking, canceled) in ((n, row) for n in range(times) for row in ROWS):
            if walking and split or wanted and name not in wanted.split(";"):
                continue
            row = {"name": name + (f" ({turn + 1})" if turn else ""), "arms": list(arms), "walking": walking, "canceled": canceled, "goals": [], "usage": []}
            rows.append(row)
            start = {"goals": []}
            first = send(start, -1, ("left", "right"), 0.0, START_S)
            until = d.clock + START_S + 2.0
            while first["answered"] is None and d.clock < until:
                d.rclpy.spin_once(d.node, timeout_sec=0.02)
            row["start"] = first
            d.spin_for(REST_S)
            d.mark("row", row=name)
            twist = Twist()
            twist.linear.x = WALK if walking else 0.0
            row["t0"] = t0 = d.clock
            k, seconds, next_usage, next_cmd = 0, CANCEL_AFTER_S if canceled else ROW_S, 0.0, 0.0
            while d.clock < t0 + seconds:
                d.rclpy.spin_once(d.node, timeout_sec=0.002)
                now = d.clock
                if now >= t0 + k * PERIOD_S and now < t0 + seconds:
                    send(row, k, arms, ahead(k + 1), LAST_S)
                    k += 1
                if walking and now >= next_cmd:
                    cmd_pub.publish(twist)
                    next_cmd = now + 0.02
                if pid and time.time() >= next_usage:
                    row["usage"].append([now - t0, *usage(pid)])
                    next_usage = time.time() + 1.0
            row["t1"] = d.clock
            if canceled:
                until = d.clock + 1.0
                while row["goals"][-1]["accepted"] is None and d.clock < until:
                    d.rclpy.spin_once(d.node, timeout_sec=0.002)
                row["cancel_sent"] = d._sim()
                row["handle"].cancel_goal_async()
                d.spin_for(STOP_S)
            else:
                until = d.clock + LAST_S + 2.0
                while row["goals"][-1]["answered"] is None and d.clock < until:
                    d.rclpy.spin_once(d.node, timeout_sec=0.01)
                    if walking and d.clock >= next_cmd:
                        cmd_pub.publish(twist)
                        next_cmd = d.clock + 0.02
            cmd_pub.publish(Twist())
            d.spin_for(REST_S)
            row["t2"] = d.clock
            save()
        d.mark("rows_end")
        d.spin_for(2.0)
        return 0
    finally:
        save()
        try:
            d.finish()
        finally:
            d.close()


if __name__ == "__main__":
    sys.exit(main())
