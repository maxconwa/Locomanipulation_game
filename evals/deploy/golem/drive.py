"""The deploy test's driver, in GOLEM's ros container (run.sh starts it): confirm the engage as the operator does,
wait for the policy node's release of the sim's elastic band, then send THE command program (evals/common/program.py,
its moves and stops from "standing free" on) on /cmd_vel at 50 Hz of sim time, and, if the export takes arm goals,
ARMS_ONLY_GOALS standing goals from its goal table on /grasp_frame_target (custom_ros_messages/GraspFrameTarget), one
at a time, GOAL_EVERY_S each, then the rest pose. The goal table's rows are wrist (*_wrist_yaw_link) poses and the
action takes each arm's grasp frame: each row is turned into the grasp-frame pose that puts the wrist there by
lmg_deploy's own wrist -> grasp-frame transform (grasp_goal.GraspFrames), on the URDF lmg_sim gives marl_deploy_node
(golem_ros2_models' H1-2 URDF), which turns it back into the same wrist goal. Each grasp frame's distance and angle
to its target, from /left_grasp_frame_pose and /right_grasp_frame_pose (pelvis frame, measured), go to
lmg_evals.npz; each goal's slot end and the action's result to events.json. Every segment is marked in events.json
(with its sim time); GOLEM's stack-test driver records /cmd_vel, /lowcmd's writers and SLAM's streams (drive.npz).
Python 3.10 + rclpy, numpy, yaml and GOLEM's core_ws install (the ros image's).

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

POLICY = "/home/code/core_ws/src/lmg_deploy/policies/h12"
PUBLISH_DT = 0.02   # s of sim time between /cmd_vel messages
WALL_LIMIT = 900.0  # s: the program must finish within this wall time
RESULT_WAIT_S = 5.0  # s of wall time a goal's result may take after its slot before the goal is canceled
ARMS = ("left", "right")


def grasp_frames(cfg: dict, urdf: str | None = None):
    """lmg_deploy's wrist <-> grasp-frame transform (grasp_goal.GraspFrames), on the URDF lmg_sim gives
    marl_deploy_node (default: golem_ros2_models' urdf_path("h12")); cfg: the deploy config (joint names, wrists)."""
    from lmg_deploy.controller import ARM_START, NUM_JOINTS
    from lmg_deploy.grasp_goal import GRASP_FRAMES, GraspFrames
    from lmg_deploy.kinematics import ArmKinematics
    if urdf is None:
        from golem_ros2_models.paths import urdf_path
        urdf = urdf_path("h12")
    names = cfg["joint_names"]
    kin = ArmKinematics(urdf, joint_names=names, ee_frames=cfg["arms"]["ee_frames"],
                        arm_joint_names=[names[ARM_START:ARM_START + 7], names[ARM_START + 7:]],
                        extra_frames=list(GRASP_FRAMES))
    kin.update(np.zeros(NUM_JOINTS))
    return GraspFrames(kin)


def grasp_targets(frames, wrist_poses) -> list[np.ndarray]:
    """Per arm, the grasp-frame pose (x, y, z, qw, qx, qy, qz; pelvis frame) that puts its wrist at wrist_poses[arm]."""
    out = []
    for arm, row in enumerate(wrist_poses):
        row = np.asarray(row, dtype=np.float64)
        pos, quat = frames.grasp_pose(arm, row[:3], row[3:7] / np.linalg.norm(row[3:7]))
        out.append(np.concatenate([pos, quat]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from custom_ros_messages.action import GraspFrameTarget
    from geometry_msgs.msg import PoseStamped, Twist
    from lmg_deploy.grasp_goal import pose_error
    from rclpy.action import ActionClient
    from std_msgs.msg import String
    settings = yaml.safe_load(open(os.path.join(POLICY, "export.yaml")))
    r = settings.get("command_ranges") or {}
    full = tuple(float(max(abs(v[0]), abs(v[1]))) for v in (r.get("lin_vel_x", [-0.55, 0.55]),
                                                            r.get("lin_vel_y", [-0.54, 0.54]),
                                                            r.get("ang_vel_z", [-0.97, 0.97])))
    d = stack_test.Driver(a.out)
    d.name = "lmg_evals"
    cmd_pub = d.node.create_publisher(Twist, "/cmd_vel", 10)
    grasp_client = ActionClient(d.node, GraspFrameTarget, "/grasp_frame_target")
    d.info["program_full"] = list(full)
    # (sim t, left m, right m, left rad, right rad): each grasp frame's error to its current target; (sim t, the
    # node's state on a change)
    grasp, states = [], []
    targets = [None, None]   # per arm, the current goal's grasp-frame target (x y z qw qx qy qz, pelvis frame)
    measured = [None, None]  # per arm, (sim t, the latest measured grasp-frame pose)

    def on_grasp_pose(arm, m):
        p, o = m.pose.position, m.pose.orientation
        measured[arm] = (d._sim(), np.array([p.x, p.y, p.z, o.w, o.x, o.y, o.z]))
        if all(x is not None for x in targets) and all(x is not None for x in measured):
            errors = [pose_error(measured[a][1][:3], measured[a][1][3:], targets[a][:3], targets[a][3:])
                      for a in range(2)]
            grasp.append([d._sim(), errors[0][0], errors[1][0], errors[0][1], errors[1][1]])
    for arm, side in enumerate(ARMS):
        d.node.create_subscription(PoseStamped, f"/{side}_grasp_frame_pose",
                                   lambda m, arm=arm: on_grasp_pose(arm, m), 10)

    def grasp_goal(poses, name, **extra):
        """Send one /grasp_frame_target goal on both arms' grasp frames (poses: per arm x y z qw qx qy qz, pelvis
        frame), timeout GOAL_EVERY_S; spin GOAL_EVERY_S of sim time, then take its result (canceled if it has none
        within RESULT_WAIT_S). Only one goal is ever out: the server queues the goals it gets."""
        goal = GraspFrameTarget.Goal()
        for stamped, pose in ((goal.left, poses[0]), (goal.right, poses[1])):
            stamped.header.frame_id = "pelvis"
            stamped.pose.position.x, stamped.pose.position.y, stamped.pose.position.z = (float(v) for v in pose[:3])
            (stamped.pose.orientation.w, stamped.pose.orientation.x, stamped.pose.orientation.y,
             stamped.pose.orientation.z) = (float(v) for v in pose[3:7])
        goal.plan = False
        goal.timeout.sec = int(program.GOAL_EVERY_S)
        goal.timeout.nanosec = int(round((program.GOAL_EVERY_S % 1.0) * 1e9))
        targets[:] = [np.asarray(p, dtype=np.float64) for p in poses]
        handle = d.wait_future(grasp_client.send_goal_async(goal), 10.0) if grasp_client.server_is_ready() else None
        accepted = handle is not None and handle.accepted
        d.mark(name, accepted=accepted, target=[[round(float(v), 6) for v in p] for p in poses], **extra)
        d.spin_for(program.GOAL_EVERY_S)
        slot_end = d.clock
        status, success, message = None, False, "not accepted"
        if accepted:
            future = handle.get_result_async()
            result = d.wait_future(future, RESULT_WAIT_S)
            if result is None:
                d.wait_future(handle.cancel_goal_async(), RESULT_WAIT_S)
                result = d.wait_future(future, RESULT_WAIT_S)
            if result is not None:
                status, success, message = int(result.status), bool(result.result.success), result.result.message
            else:
                message = "no result"
        d.mark(f"{name}_end", slot_end=slot_end, status=status, success=success, message=message, **extra)

    def on_state(m):
        if not states or states[-1][1] != m.data:
            states.append((d._sim(), m.data))
            d.mark("node_state", state=m.data)
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    d.node.create_subscription(String, "/marl_deploy_node/state", on_state, QoSProfile(
        depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    try:
        d.mark("drive_start")
        if not d.wait_band_released(timeout=300.0, refusals=bringup_test.LAUNCH_REFUSALS, confirm=True,
                                    confirm_service="/marl_deploy_node/confirm_engage"):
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
        if settings.get("arm_goals") and settings.get("arm_seed_table"):
            cfg = yaml.safe_load(open(os.path.join(POLICY, "h12.yaml")))
            cfg.update(settings)
            frames = grasp_frames(cfg)
            table = np.load(os.path.join(POLICY, os.path.basename(settings["arm_seed_table"])))
            rows = [table[f"poses_{i}"] for i in range(2)]
            rng = np.random.default_rng(0)
            grasp_client.wait_for_server(timeout_sec=10.0)
            for g in range(program.ARMS_ONLY_GOALS):
                # a wrist row of each arm's goal table (seed 0, left then right), as its grasp-frame pose
                wrists = [rows[arm][rng.integers(len(rows[arm]))] for arm in range(2)]
                grasp_goal(grasp_targets(frames, wrists), "arm_goal", index=g)
            # back to the navigation rest pose (export.yaml rest_pose: wrist poses), as a goal
            grasp_goal(grasp_targets(frames, settings["rest_pose"]), "arms_rest")
            d.mark("arms_end")
            d.spin_for(2.0)
        d.spin_for(stack_test.SETTLE_S)
        return 0
    finally:
        np.savez(os.path.join(a.out, "lmg_evals.npz"), grasp=np.array(grasp, float).reshape(-1, 5))
        try:
            d.finish()
        finally:
            d.close()


if __name__ == "__main__":
    sys.exit(main())
