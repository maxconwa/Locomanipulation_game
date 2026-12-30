"""The gate's planned arm moves (run.sh with PART=planned): golem_skills plans them through golem_ompl and sends them to the
policy, as its skills do, and what the arms did is measured against the path golem_ompl had checked. The path is held fixed in
the world where the robot stood when it was asked for, as a table stands: a pelvis that sways or leans counts. How far the arms
are from it in the moving pelvis frame is measured as well (*_pelvis_*), to tell the arms' share. Three roles, all in GOLEM's
ros container:

    planned.py --out /out             confirm the engage as the operator does, wait for the band's release, start --skills
    planned.py --skills --out /out    one SkillsNode of golem_skills in this process: per move of planned_moves.json its
                                      goto_posture() to where the move started, then to its goal -> planned.json;
                                      record_plans/ keeps the planner's answers -> plans.jsonl
    planned.py --measure --out /out   after the sim: its own joint angles (sim.npz, 50 Hz) against each checked path
                                      -> measured.json, which planned_score.py judges

The planner listens to one obstacle cloud, CLOUD (run.sh launches it so), which is published here: a point
far away, or for a move with a cube the cube's surface, in the pelvis frame as the paths are, half way along the path
the planner gave for the same move without it. Nothing of it is in the sim: an arm that goes through it is measured, not
stopped.

Only golem_skills' goto_posture(name, posture, plan) and the planner's server are used, not how a path becomes goals, so a GOLEM
from before #227 (lmg_deploy follows the path itself) is measured alike."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MOVES = os.path.join(HERE, "planned_moves.json")
SERVICE = "/plan_arm_trajectory"
PLANS = "plans.jsonl"
CLOUD = "/gate/obstacles"
CUBE_M, CUBE_STEP_M = 0.06, 0.01
STAND_S = 3.0          # s of sim time to stand before the first move
REST_S = 1.0           # s of sim time between moves, and for the planner to hear a new cloud
READY_S = 90.0         # s of wall time for golem_skills to hear the robot and the planner
WALL_LIMIT = 1200.0    # s of wall time for all moves
FINER = 4              # points a path's step is cut into, so that the nearest one is within about 2 mm along it
ARMS = ("left", "right")
DIRECT = "direct path"   # how golem_ompl's message starts when it went straight
# goes at a move with a cube, while the planner goes straight past it: its paths differ from one time to the next, and the cube
# stands on an earlier one. The next go has it on the path just taken. Every go is judged as a move; only the last for its cube
CUBE_GOES = 4


class Body:
    """The H1-2's arms as the planner sees them: its collision spheres and grasp frames at 27 joint angles, pelvis frame."""

    def __init__(self):
        from golem_ompl.voxel_obstacles import ArmSpheres
        try:
            from golem_control.model.profile import load_profile
            from golem_control.model.robot_model import RobotModel
        except ImportError:   # a GOLEM from before golem_control (46a8ce6d)
            from golem_upper_ik.core.robot_model import RobotModel
            from golem_upper_ik.profile import load_profile
        self.profile = load_profile("h12")
        self.joints = list(self.profile.body_joints)
        self.upper = [i for i, n in enumerate(self.joints) if n.startswith(("torso", "left_shoulder", "left_elbow", "left_wrist",
                                                                            "right_shoulder", "right_elbow", "right_wrist"))]
        self.model = RobotModel(self.profile)
        self.spheres = ArmSpheres(self.profile)
        self.radii = self.spheres.radii[self.spheres.arm]
        self.frames = {a: f.name for a, f in zip(ARMS, self.profile.grasp_frames)}

    def arms(self, q):
        """The arm spheres' centres (K, 3) m."""
        return self.spheres.centers(q)[self.spheres.arm]

    def hand(self, arm, q):
        """The arm's grasp frame's place (3,) m."""
        return np.array(self.model.get_frame_transformation_body(self.frames[arm], q))[:3, 3]

    def path(self, plan):
        """A plan's path as (N, 27) rad: the joints it names, the others as measured when it was asked for."""
        q0 = np.array([plan["measured"][n] for n in self.joints])
        rows = np.repeat(q0[None], len(plan["path"]), axis=0)
        rows[:, [self.joints.index(n) for n in plan["names"]]] = np.array(plan["path"], float)
        return rows


def cube(centre):
    """The points of a cube's surface (N, 3) m, CUBE_STEP_M apart."""
    line = np.linspace(-CUBE_M / 2, CUBE_M / 2, int(round(CUBE_M / CUBE_STEP_M)) + 1)
    grid = np.stack(np.meshgrid(line, line, line), -1).reshape(-1, 3)
    return np.asarray(centre) + grid[np.isclose(np.abs(grid).max(1), CUBE_M / 2)]


def half_way(body, plan, arms):
    """The place half way along a plan's path of the hand that goes farthest."""
    rows = body.path(plan)
    ways = [np.array([body.hand(a, q) for q in rows]) for a in arms]
    gone = [np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(w, axis=0), axis=1))] for w in ways]
    far = int(np.argmax([g[-1] for g in gone]))
    return ways[far][int(np.searchsorted(gone[far], 0.5 * gone[far][-1]))]


def plans(out, t0, t1):
    """The plans asked for from t0 to t1 (s of sim time), in order."""
    path = os.path.join(out, PLANS)
    if not os.path.isfile(path):
        return []
    with open(path) as lines:
        return [p for p in map(json.loads, lines) if t0 <= p["asked"] <= t1]


# -- the skills' process -----------------------------------------------------------


def skills(out, ros_args):
    """Run the moves; write planned.json after each."""
    import rclpy
    from custom_ros_messages.srv import PlanArmTrajectory
    from golem_skills.node import SkillsNode
    from rclpy.executors import MultiThreadedExecutor
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import Header
    rclpy.init(args=ros_args)
    node = SkillsNode()
    shown = {"points": np.array([[5.0, 5.0, 5.0]])}
    pub = node.create_publisher(PointCloud2, CLOUD, 10)

    def show():
        pub.publish(point_cloud2.create_cloud_xyz32(Header(stamp=node.get_clock().now().to_msg(), frame_id="pelvis"),
                                                    shown["points"].tolist()))
    node.create_timer(0.1, show)
    executor = MultiThreadedExecutor(num_threads=8)
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    body, record = Body(), {"moves": []}
    planner = node.create_client(PlanArmTrajectory, SERVICE)   # only asked whether the server is there

    def rest(seconds):
        end = node.robot_now() + seconds
        while node.robot_now() < end:
            time.sleep(0.02)

    until = time.time() + READY_S
    while True:
        state = node.latest_joint_state()
        missing = [text for text, there in (
            ("golem_ompl's planner", planner.service_is_ready()),
            ("/joint_states of every joint", state is not None and set(body.joints) <= set(state.name)),
            ("a heartbeat", node.arm_halt_reason() is None)) if not there]
        if not missing:
            break
        if time.time() > until:
            raise RuntimeError(f"golem_skills is not ready after {READY_S:.0f} s: {'; '.join(missing)}")
        time.sleep(0.2)
    again = []
    fallback = getattr(node, "_posture_fallback", None)   # gone since GOLEM #299: without a plan the hands stay where they are

    def climb_and_plan_again(*args, **kwargs):
        """goto_posture's second try, after a refused plan: counted, then made."""
        again.append(1)
        return fallback(*args, **kwargs)
    if fallback is not None:
        node._posture_fallback = climb_and_plan_again
    # a GOLEM that still has unplanned moves is asked for a planned one; a newer one plans every posture
    planned = {"plan": True} if "plan" in inspect.signature(node.goto_posture).parameters else {}

    def go(move, role):
        """One planned move by golem_skills' goto_posture; its record."""
        node._arm_halt_reason = None   # as at the start of a skill: a halt lasts for the skill it happened in
        posture = {a: (*p[:3], p[4], p[5], p[6], p[3]) for a, p in move[role].items()}   # its order is x y z qx qy qz qw
        again.clear()
        t0 = node.robot_now()
        ok = node.goto_posture(f"{move['name']} ({role})", posture, **planned)
        halt = node._arm_halt_reason
        rest(REST_S)
        record["moves"].append({"name": move["name"], "role": role, "arms": sorted(move[role]), "cube": None, "t0": t0,
                                "t1": node.robot_now(), "ok": bool(ok), "halt": halt, "again": len(again)})
        return record["moves"][-1]

    paths = {}   # move name -> the plan it ran
    for move, n in ((move, n) for move in json.load(open(MOVES))["moves"] for n in range(CUBE_GOES if move["cube"] else 1)):
        without = move["name"].removesuffix(", cube in the way")
        if n and not done["past_cube"]:
            continue   # the cube was in the way, or the move failed
        first = go(move, "start")
        centre = None
        if move["cube"]:
            plan = paths.get(without)
            if plan is not None:
                centre = half_way(body, plan, move["goal"])
                shown["points"] = cube(centre)
                rest(REST_S)
        done = go(move, "goal")
        shown["points"] = np.array([[5.0, 5.0, 5.0]])
        found = [p for p in plans(out, done["t0"], done["t1"]) if p["path"]]
        past = centre is not None and bool(found) and found[-1]["message"].startswith(DIRECT) and n + 1 < CUBE_GOES
        first["past_cube"] = done["past_cube"] = past
        done["cube"] = None if centre is None or past else [float(v) for v in centre]
        done["wants_cube"] = bool(move["cube"]) and not past
        if found:
            paths[without if past else move["name"]] = found[-1]
        json.dump(record, open(os.path.join(out, "planned.json"), "w"))
    record["finished"] = True
    json.dump(record, open(os.path.join(out, "planned.json"), "w"))
    os._exit(0)   # the node's threads need no goodbye


# -- the driver --------------------------------------------------------------------


def drive(out) -> int:
    """Engage, run the skills' process beside the recording, and end the run."""
    sys.path[:0] = ["/home/code/tests/sim", "/home/code/tests/g1"]
    import test_sim_bringup as bringup_test   # GOLEM's test helpers, mounted read-only
    import test_sim_stack as stack_test
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String
    from evals.deploy.golem import controllers
    names = controllers.chosen()
    d = stack_test.Driver(out)
    d.name = "lmg_evals"
    states = []

    def on_state(m):
        if not states or states[-1] != m.data:
            states.append(m.data)
            d.mark("node_state", state=m.data)
    d.node.create_subscription(String, names["state"], on_state, QoSProfile(
        depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    try:
        d.mark("drive_start")
        if not d.wait_band_released(timeout=300.0, refusals=bringup_test.LAUNCH_REFUSALS, confirm=True,
                                    confirm_service=names["confirm"]):
            d.mark("not_engaged")
            return 1
        d.spin_for(STAND_S)
        d.mark("moves_start")
        with open(os.path.join(out, "skills.log"), "w") as log:
            child = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "--skills", "--out", out, "--ros-args",
                                      "-p", "use_sim_time:=true", "-p", "wait_for_services:=false", "-p", "record_runs:=false",
                                      *os.environ.get("SKILLS_ARGS", "").split()],
                                     stdout=log, stderr=subprocess.STDOUT)
            give_up = time.time() + WALL_LIMIT
            while child.poll() is None and time.time() < give_up:
                d.spin()
            if child.poll() is None:
                child.kill()
                d.mark("wall_limit")
        d.mark("moves_end", exit=child.wait())
        return 0 if child.returncode == 0 else 1
    finally:
        try:
            d.finish()
        finally:
            d.close()


# -- the measurement ---------------------------------------------------------------


def off_path(measured, path):
    """How far the measured (T, K, D) are from the nearest of the path's (N, K, D), a row's distance being its worst K's:
    (T,)."""
    out = np.empty(len(measured))
    for t, row in enumerate(measured):
        out[t] = np.linalg.norm(path - row, axis=2).max(1).min()
    return out


def room(centres, radii, points):
    """The least distance of the points (P, 3) from the spheres' surfaces, over centres (T, K, 3); under 0: inside one."""
    return min(float((np.linalg.norm(c[:, None] - points[None], axis=2).min(1) - radii).min()) for c in centres)


def turned(quat):
    """A quaternion (w x y z) as a 3x3."""
    w, x, y, z = quat / np.linalg.norm(quat)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def measure(out):
    """Compare the sim's joint angles and pelvis with each move's checked path; write measured.json."""
    body = Body()
    record = json.load(open(os.path.join(out, "planned.json")))
    places = json.load(open(os.path.join(out, "joint_qpos.json")))
    # the sim's names: robot0_ before the robot's own, and left_leg_ for a leg's left_
    places = {k.removeprefix("robot0_").replace("_leg_", "_"): v for k, v in places.items()}
    columns = [places[n] for n in body.joints]
    sim = np.load(os.path.join(out, "sim.npz"))
    t, q = sim["t"], sim["qpos"][:, columns].astype(float)
    rows = []
    for move in record["moves"]:
        asked = plans(out, move["t0"], move["t1"])
        row = {k: move.get(k) for k in ("name", "role", "ok", "halt", "again", "cube", "wants_cube", "past_cube")}
        row.update(plans=len(asked), refusals=[p["message"] for p in asked if not p["planned"]], how=asked[-1]["message"] if asked else None)
        # the plan the arms ran: the last one with a path (before #227 the policy's node asks for up to three and runs the first
        # it finds clear; a second try of golem_skills' is counted in again, and fails the move)
        ran = [p for p in asked if p["path"]]
        seen = np.flatnonzero((t >= ran[-1]["answered"]) & (t <= move["t1"])) if ran else []
        if len(seen):
            plan, path = ran[-1], body.path(ran[-1])
            fine = np.concatenate([path[:1]] + [a + (b - a) * np.arange(1, FINER + 1)[:, None] / FINER for a, b in zip(path, path[1:])])
            then = int(np.argmin(np.abs(t - plan["asked"])))   # where the robot stood when the plan was asked for
            R0, p0 = turned(sim["quat"][then]), sim["pelvis"][then]
            now = [(turned(sim["quat"][i]), sim["pelvis"][i]) for i in seen]

            def stood(x):
                """Points of the pelvis frame, in the world as the robot stood then."""
                return x @ R0.T + p0

            def world(xs):
                """Each sample's points of the pelvis frame (T, K, 3), in the world."""
                return np.array([x @ R.T + p for x, (R, p) in zip(xs, now)])
            arms_p, arms_m = (np.array([body.arms(x) for x in xs]) for xs in (fine, q[seen]))
            hands_p, hands_m = (np.array([[body.hand(a, x) for a in move["arms"]] for x in xs]) for xs in (fine, q[seen]))
            arm, hand = off_path(world(arms_m), stood(arms_p)), off_path(world(hands_m), stood(hands_p))
            joint = off_path(q[seen][:, body.upper][..., None], fine[:, body.upper][..., None])
            row.update(
                arm_off_m=float(arm.max()), hand_off_m=float(hand.max()), joint_off_rad=float(joint.max()),
                arm_off_pelvis_m=float(off_path(arms_m, arms_p).max()), hand_off_pelvis_m=float(off_path(hands_m, hands_p).max()),
                arm_off_at_s=float(t[seen][arm.argmax()] - plan["answered"]), seconds=float(t[seen][-1] - plan["answered"]),
                pelvis_moved_m=float(max(np.linalg.norm(p - p0) for _, p in now)),
                pelvis_turned_rad=float(max(np.arccos(np.clip((np.trace(R0.T @ R) - 1) / 2, -1, 1)) for R, _ in now)),
                torso_turn_rad=float(np.ptp(q[seen, body.upper[0]])), samples=len(seen),
                hand_way_m=float(max(np.linalg.norm(np.diff(hands_p[:, i], axis=0), axis=1).sum() for i in range(hands_p.shape[1]))))
            if move.get("cube"):
                points = cube(move["cube"])
                row.update(path_room_m=room(arms_p, body.radii, points), room_m=room(world(arms_m), body.radii, stood(points)),
                           room_pelvis_m=room(arms_m, body.radii, points))
        rows.append(row)
    json.dump({"moves": rows, "finished": bool(record.get("finished"))}, open(os.path.join(out, "measured.json"), "w"), indent=1)
    print(f"{len(rows)} moves measured")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skills", action="store_true")
    ap.add_argument("--measure", action="store_true")
    a, rest = ap.parse_known_args()
    if a.skills:
        return skills(a.out, rest)
    if a.measure:
        return measure(a.out)
    return drive(a.out)


if __name__ == "__main__":
    sys.exit(main())
