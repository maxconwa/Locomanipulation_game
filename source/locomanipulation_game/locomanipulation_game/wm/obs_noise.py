"""The observation noise the task trains its actors with, for re-adding it outside the world model (the recorded o is
noise-free): schema.meta["obs_noise"].

obs_noise_meta(env, schema) reads the NOMINAL noise, the task cfg's, even from a noise-off env: the obs terms' noise
cfgs stay in env.cfg (noise_off only turns the groups' corruption off), and configure_cfg keeps the IMU's nominal cfg
as env.cfg's _wm_nominal_imu before zeroing it. Per obs term: its group (agent), its column slice [start, size] in the
recorded o, the noise type and parameters. Plus the torso IMU's model (noise inside the observation functions and the
gyro's low-pass, lowstate_imu.py) and the encoder offsets, with pointers to their per-episode draws in xi.
"""

from __future__ import annotations

import dataclasses
import math

import torch


def _plain(v):
    if isinstance(v, torch.Tensor):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    return str(v)


def _noise_params(noise) -> dict | None:
    if noise is None:
        return None
    fields = {f.name: getattr(noise, f.name) for f in dataclasses.fields(noise) if f.name != "func"}
    return {"type": type(noise).__name__, **{k: _plain(v) for k, v in fields.items()}}


def obs_noise_meta(env, schema) -> dict:
    """schema.meta["obs_noise"] (module docstring)."""
    om, cfg = env.observation_manager, env.cfg
    nominal = getattr(cfg, "_wm_nominal_corruption", None) or {}
    terms = []
    for group, (start, _) in schema.obs_groups.items():
        group_cfg = getattr(cfg.observations, group)
        col = start
        for name, dims in zip(om._group_obs_term_names[group], om._group_obs_term_dim[group]):
            size = int(math.prod(dims))
            term_cfg = getattr(group_cfg, name, None)
            terms.append({"group": group, "term": name, "o_slice": [col, size],
                          "func": getattr(getattr(term_cfg, "func", None), "__name__", None),
                          "noise": _noise_params(getattr(term_cfg, "noise", None)),
                          "corrupted_in_training": bool(nominal.get(group, getattr(group_cfg, "enable_corruption",
                                                                                    False)))})
            col += size
    imu = getattr(cfg, "_wm_nominal_imu", None) or cfg.lowstate_imu
    xi = {g.name: [g.start, g.size] for g in schema.xi_groups}
    imu_meta = {
        "model": "lowstate_imu.LowstateImu: projected_gravity from the lagged, biased quaternion with a fresh roll/pitch "
                 "noise rotation each policy step; base_ang_vel = low-passed (cfg gyro_lowpass_hz, at the physics "
                 "rate) gyro + bias + Gaussian noise + vibration (std vibration_per_target_rate x vib_gain x the legs' "
                 "rms target change, a sine at vib_hz with phase vib_phase)",
        "cfg": {f.name: _plain(getattr(imu, f.name)) for f in dataclasses.fields(imu)},
        "gyro_lowpass_hz": float(cfg.gyro_lowpass_hz),
        "xi": {k: v for k, v in xi.items() if k.startswith("imu/")},
        "obs_terms": ["base_ang_vel (lowstate_gyro)", "projected_gravity (lowstate_projected_gravity)"],
    }
    enc = getattr(cfg, "_wm_nominal_encoder_offset_rad", cfg.encoder_offset_rad)
    encoder = {"rad_by_pattern": _plain(enc), "xi": xi.get("encoder_offset"),
               "effect": "actors' joint_pos reads angle + offset (on the encoder_offset joints); the motor holds "
                         "target - offset. Zero in noise-off data."}
    return {"terms": terms, "imu": imu_meta, "encoder_offset": encoder,
            "note": "o is recorded noise-free; the actor groups' terms with corrupted_in_training get their noise in "
                    "training. The IMU's noise lives inside its observation functions and the gyro's low-pass state "
                    "(not a term noise cfg)."}
