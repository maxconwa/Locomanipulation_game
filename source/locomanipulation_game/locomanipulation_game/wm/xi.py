"""The compact sim context xi: the episode's domain-randomization draws as physical parameters, each derived from what
its event term wrote (or its ratio to the default), not the raw buffers (wm/state_spec.SPEC's xi paths, which the
round-trip test writes: WMRecorder(xi_mode="raw")).

compact_xi(env) -> OrderedDict name -> (num_envs, k) float32. The startup draws (masses, COMs, friction, the wrists'
passive joint friction, the hip-roll springs) are read once per env object and cached; the per-reset ones (the
hip-roll rigid flags since the drive's reset redraw included: hip_roll/rigid is re-read) every call.
"""

from __future__ import annotations

from collections import OrderedDict

import torch

ARM_LINK_PATTERN = r"(left|right)_(shoulder_(pitch|roll|yaw)|elbow|wrist_(roll|pitch|yaw))_link"
WRISTS = ["left_wrist_yaw_link", "right_wrist_yaw_link"]
FEET = ["left_ankle_roll_link", "right_ankle_roll_link"]


def _static(env) -> OrderedDict:
    """The startup draws, from PhysX (cached on the env as _wm_static_xi)."""
    cached = getattr(env, "_wm_static_xi", None)
    if cached is not None:
        return cached
    robot = env.scene["robot"]
    dev = env.device
    view = robot.root_physx_view
    masses, coms, materials = view.get_masses(), view.get_coms(), view.get_material_properties()
    default = robot.data.default_mass.cpu()
    torso = robot.find_bodies("torso_link")[0][0]
    ev = getattr(env.cfg.events, "arm_link_mass", None)  # the arm mass draw's own bodies, else the pattern
    pattern = ev.params["asset_cfg"].body_names if ev is not None else ARM_LINK_PATTERN
    arms = robot.find_bodies(pattern, preserve_order=True)[0]
    wrists = robot.find_bodies(WRISTS, preserve_order=True)[0]
    out = OrderedDict()
    out["mass/torso_add_kg"] = (masses[:, torso] - default[:, torso]).unsqueeze(1)
    out["mass/arm_link_scale"] = masses[:, arms] / default[:, arms]
    out["com/wrist_pos_b"] = coms[:, wrists, :3].reshape(len(masses), -1)  # the payloads move them
    # friction: each foot's shapes' mean (static, dynamic), and the mean over every shape
    term = env.event_manager.get_term_cfg("physics_material").func
    per_body = getattr(term, "num_shapes_per_body", None)
    feet = robot.find_bodies(FEET, preserve_order=True)[0]
    cols = []
    if per_body is not None:
        for b in feet:
            start = sum(per_body[:b])
            cols.append(materials[:, start:start + per_body[b], :2].mean(dim=1))
    else:
        cols.append(materials[:, :, :2].mean(dim=1))
    out["friction/feet"] = torch.cat(cols, dim=1)
    out["friction/mean"] = materials[:, :, :2].mean(dim=1)
    wf = getattr(env, "wrist_friction", None)  # the wrists' passive friction (events.wrist_friction, startup draw)
    if isinstance(wf, dict) and torch.is_tensor(wf.get("friction")):
        n = env.num_envs
        out["wrist_friction/coulomb_nm"] = wf["friction"].reshape(n, -1).cpu() if wf["friction"].shape[0] == n \
            else wf["friction"].reshape(1, -1).expand(n, -1).cpu()
        out["wrist_friction/viscous_nms"] = wf["viscous"].reshape(n, -1).cpu() if wf["viscous"].shape[0] == n \
            else wf["viscous"].reshape(1, -1).expand(n, -1).cpu()
    jf = getattr(env, "joint_friction", None)  # 2026-12-16 27-joint mode-1 measured passive friction DR
    if isinstance(jf, dict) and torch.is_tensor(jf.get("friction")):
        n = env.num_envs
        out["joint_friction/coulomb_nm"] = jf["friction"].reshape(n, -1).cpu()
        out["joint_friction/viscous_nms"] = jf["viscous"].reshape(n, -1).cpu()
    drive = getattr(env, "hip_roll_drive", None)
    if drive is not None:
        out["hip_roll/spring_k"] = drive.spring_k.cpu()
        out["hip_roll/spring_c"] = drive.spring_c.cpu()
        if hasattr(drive, "rotor_inertia"):
            out["hip_roll/rotor_inertia"] = drive.rotor_inertia.cpu()
    out = OrderedDict((k, v.float().to(dev)) for k, v in out.items())
    env._wm_static_xi = out
    return out


def _actuator_groups(env):
    """The explicit PD actuators the actuator_scales event draws for, in robot.actuators order."""
    from isaaclab.actuators import IdealPDActuator

    return [(n, a) for n, a in env.scene["robot"].actuators.items() if isinstance(a, IdealPDActuator)]


def compact_xi(env) -> OrderedDict:
    """The compact xi (module docstring)."""
    n, dev = env.num_envs, env.device
    out = OrderedDict(_static(env))
    drive = getattr(env, "hip_roll_drive", None)
    if drive is not None:  # redrawn at each reset with HipRollDriveCfg.warm_start_rigid (the drive's curriculum)
        out["hip_roll/rigid"] = drive.rigid.float().unsqueeze(1)
    # the motors' gain and strength draws per joint (mdp.randomize_actuator_scales: kp, kd x gain x strength,
    # the effort limit x strength), from the nominal values the event keeps
    nominal = getattr(env, "_actuator_nominal", {})
    gains, strengths = [], []
    for name, act in _actuator_groups(env):
        if name not in nominal:
            gains.append(torch.ones(n, act.num_joints, device=dev))
            strengths.append(torch.ones(n, act.num_joints, device=dev))
            continue
        kp0, _, limit0 = nominal[name]
        strength = act.effort_limit / limit0
        strengths.append(strength)
        gains.append(act.stiffness / (kp0 * strength))
    out["actuator/gain"] = torch.cat(gains, dim=1)
    out["actuator/strength"] = torch.cat(strengths, dim=1)
    delay = getattr(env, "_delay_steps", None)
    out["delay_substeps"] = (delay.float() if delay is not None else torch.zeros(n, device=dev)).unsqueeze(1)
    imu = env.lowstate_imu
    out["imu/lag_samples"] = imu.lag.float().unsqueeze(1)
    out["imu/gyro_bias"] = imu.gyro_bias
    out["imu/bias_quat"] = imu.bias_quat
    out["imu/vibration"] = torch.cat([imu.vib_gain.unsqueeze(1), imu.vib_hz.unsqueeze(1), imu.vib_phase], dim=1)
    # the encoders' offsets, on the joints that draw them (zeros when the cfg has none)
    joints = _encoder_joints(env)
    offsets = getattr(env, "encoder_offset", None)
    out["encoder_offset"] = offsets[:, joints] if offsets is not None else torch.zeros(n, len(joints), device=dev)
    out["lambdas"] = env.reward_share.lambdas
    limit = env.episode_limit if env.episode_limit is not None else torch.full((n,), env.max_episode_length,
                                                                                 device=dev)
    out["episode_limit_s"] = limit.float().unsqueeze(1) * env.step_dt
    pre = getattr(env, "_prepose", None)
    if pre is not None:
        anchor = pre.anchor - env.scene.env_origins
        out["prepose"] = torch.cat([pre.active.float().unsqueeze(1)] + [
            getattr(pre, k).unsqueeze(1) for k in ("share0", "weight", "release_start", "release_duration",
                                                   "lower_start", "lower_duration", "lower_drop")] + [anchor], dim=1)
    return OrderedDict((k, v.float()) for k, v in out.items())


def _encoder_joints(env) -> list[int]:
    cached = getattr(env, "_wm_encoder_joints", None)
    if cached is None:
        from locomanipulation_game.tasks.locomanip_marl.joint_noise import ENCODER_OFFSET_RAD, per_joint

        names = env.scene["robot"].joint_names
        cached = [i for i, r in enumerate(per_joint(names, ENCODER_OFFSET_RAD, 0.0)) if r > 0.0]
        env._wm_encoder_joints = cached
    return cached
