"""The deploy test's driver, in GOLEM's ros container (run.sh starts it): confirm the engage as the operator does, wait
for the policy node's release of the sim's elastic band, then send THE command program (evals/common/program.py, its
moves and stops from "standing free" on) on /cmd_vel at 50 Hz of sim time, and, if the export takes arm goals, GOLEM's
real skill goals run.sh picked (<out>/arm_goals.npz: per goal each arm's grasp-frame pose in the pelvis frame, x y z
qw qx qy qz, NaN for an arm not in it, and its recorded timeout) as /grasp_frame_target goals
(custom_ros_messages/GraspFrameTarget, frame "pelvis" as golem_skills sends them; an arm not in a goal gets no target
and holds), one at a time, the next sent once the last's result is in, as the skills wait. Per goal its outcome and
the action's feedback (each grasp frame's distance and angle to its target) go to lmg_evals.npz. Every segment is
marked in events.json (with its sim time); GOLEM's stack-test driver records /cmd_vel, /lowcmd's writers and SLAM's
streams (drive.npz). Python 3.10 + rclpy, numpy, yaml (the ros image's).

    python3 drive.py --out /out
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, "/home/code/tests/sim")
sys.path.insert(0, "/home/code/tests/g1")
import test_sim_bringup as bringup_test  # noqa: E402  (GOLEM's test helpers, mounted read-only)
import test_sim_stack as stack_test  # noqa: E402

from evals.common import program  # noqa: E402
from evals.deploy.golem import controllers  # noqa: E402

GRASP_ACTION = "/grasp_frame_target"   # the whole-body controller's, GraspFrameTarget.action
GOAL_FRAME = "pelvis"                  # the skills' goals' frame (skill_goals.npz pos_pelvis)
RESULT_SLACK_S = 30.0                  # s of wall time past a goal's timeout to wait for its result
STAND_AFTER_S = 60.0   # s of sim time stood after the last arm goal
WALK_FIRST_S = 1.5   # s of sim time a goal's velocity command is sent before the goal
PUBLISH_DT = 0.02   # s of sim time between /cmd_vel messages
WALL_LIMIT = 900.0  # s: the program must finish within this wall time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from custom_ros_messages.action import GraspFrameTarget
    from geometry_msgs.msg import PoseStamped, Twist
    from rclpy.action import ActionClient
    from std_msgs.msg import String
    names = controllers.chosen()
    settings = yaml.safe_load(open(os.path.join(names["policy"], "export.yaml")))
    # the run's velocity command range's edge per axis
    full = tuple(float(max(abs(v) for v in settings["command_ranges"][axis]))
                 for axis in ("lin_vel_x", "lin_vel_y", "ang_vel_z"))
    d = stack_test.Driver(a.out)
    d.name = "lmg_evals"
    cmd_pub = d.node.create_publisher(Twist, "/cmd_vel", 10)
    grasp = ActionClient(d.node, GraspFrameTarget, GRASP_ACTION)
    d.info["program_full"] = list(full)
    # (sim t, goal index, left m, left rad, right m, right rad): the action's feedback; per goal (index, sent sim t,
    # ended sim t, outcome: GraspFrameTarget.Result's constant, -1 refused or no result)
    feedback, results, states = [], [], []

    def on_state(m):
        if not states or states[-1][1] != m.data:
            states.append((d._sim(), m.data))
            d.mark("node_state", state=m.data)
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    d.node.create_subscription(String, names["state"], on_state, QoSProfile(
        depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    try:
        d.mark("drive_start")
        if not d.wait_band_released(timeout=300.0, refusals=bringup_test.LAUNCH_REFUSALS, confirm=True,
                                    confirm_service=names["confirm"]):
            d.mark("not_engaged")
            return 1
        segs = [s for s in program.segments(True, full) if s.kind in ("stand", "move", "stop")]
        t_off = segs[0].start
        end = program.duration(segs)
        start, give_up = d.clock, time.time() + WALL_LIMIT
        current, next_pub = None, 0.0
        while True:
            d.rclpy.spin_once(d.node, timeout_sec=0.005)
            t = d.clock - start + t_off
            if t >= end:
                break
            if time.time() > give_up:
                d.mark("wall_limit")
                return 1
            seg = program.at(segs, t)
            if seg is not current:
                current = seg
                d.mark(f"segment:{seg.name}", kind=seg.kind, vx=seg.cmd[0], vy=seg.cmd[1], wz=seg.cmd[2])
            if d.clock >= next_pub:
                msg = Twist()
                msg.linear.x, msg.linear.y, msg.angular.z = seg.cmd
                cmd_pub.publish(msg)
                next_pub = d.clock + PUBLISH_DT
            d.samples(time.time())
        cmd_pub.publish(Twist())
        d.mark("program_end")
        goals_file = os.path.join(a.out, "arm_goals.npz")
        if os.path.isfile(goals_file):
            if not grasp.wait_for_server(timeout_sec=10.0):
                d.mark("no_grasp_server", action=GRASP_ACTION)
            else:
                goals = np.load(goals_file)
                walk = Twist()

                def keep_walking():
                    """The goal's velocity command, again and again while the driver waits for its result."""
                    if walk.linear.x or walk.linear.y or walk.angular.z:
                        cmd_pub.publish(walk)
                d.node.create_timer(PUBLISH_DT, keep_walking)
                for g, (poses, timeout) in enumerate(zip(goals["poses"], goals["timeout"])):
                    goal = GraspFrameTarget.Goal()
                    for side, row in zip(("left", "right"), poses):
                        if not np.isfinite(row).all():
                            continue   # the arm not in this goal: no target, it holds
                        target = PoseStamped()
                        target.header.frame_id = GOAL_FRAME
                        pos = target.pose.position
                        pos.x, pos.y, pos.z = (float(v) for v in row[:3])
                        o = target.pose.orientation
                        o.w, o.x, o.y, o.z = (float(v) for v in row[3:7])
                        setattr(goal, side, target)
                    goal.timeout.sec = int(timeout)
                    goal.timeout.nanosec = int(round((float(timeout) % 1.0) * 1e9))
                    walk.linear.x, walk.linear.y, walk.angular.z = (float(v) for v in goals["cmd"][g])
                    if goals["cmd"][g].any():
                        d.spin_for(WALK_FIRST_S)
                    sent = d._sim()
                    d.mark("arm_goal", index=g, skill_goal=str(goals["name"][g]), timeout=float(timeout),
                           kind=str(goals["kind"][g]))

                    def on_feedback(m, g=g):
                        f = m.feedback
                        feedback.append([d._sim(), g, f.left_error_m, f.left_error_rad, f.right_error_m,
                                         f.right_error_rad])
                    handle = d.wait_future(grasp.send_goal_async(goal, feedback_callback=on_feedback), 10.0)
                    outcome, message = -1, "refused"
                    if handle is not None and handle.accepted:
                        got = d.wait_future(handle.get_result_async(), float(timeout) + RESULT_SLACK_S)
                        outcome, message = (int(got.result.outcome), got.result.message) if got is not None \
                            else (-1, "no result")
                    results.append([g, sent, d._sim(), outcome])
                    d.mark("arm_goal_result", index=g, outcome=outcome, message=message[:200])
                    if goals["cmd"][g].any():
                        walk.linear.x = walk.linear.y = walk.angular.z = 0.0
                        cmd_pub.publish(walk)
            d.mark("arms_end")
            d.spin_for(STAND_AFTER_S)   # after the last goal, 'prep': does the robot stay where it is once the arms have a goal?
            d.mark("stood_after_arms")
        d.spin_for(stack_test.SETTLE_S)
        return 0
    finally:
        np.savez(os.path.join(a.out, "lmg_evals.npz"), feedback=np.array(feedback, float).reshape(-1, 6),
                 results=np.array(results, float).reshape(-1, 4))
        try:
            d.finish()
        finally:
            d.close()


if __name__ == "__main__":
    sys.exit(main())
