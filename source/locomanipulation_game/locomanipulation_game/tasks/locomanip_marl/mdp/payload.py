"""The hands' payload and contact: an object's mass held in each gripper, and the pushes of setting it down."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
from locomanipulation_game.lab.math import quat_apply_inverse
from locomanipulation_game.lab.robot import body_props, write_body_props
from locomanipulation_game.lab.view import data as lab_data

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def jacobian_at_offset(jac: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """jac (N, 6, cols): a body's Jacobian, [linear; angular] rows, whose linear rows give the velocity of a point c;
    r (N, 3): the offset from c to another point p of the body, in jac's frame. Returns the Jacobian of p, whose linear
    rows are v_c + w x r (the angular rows unchanged)."""
    lin = jac[:, :3] + torch.cross(jac[:, 3:], r.unsqueeze(2).expand_as(jac[:, 3:]), dim=1)
    return torch.cat([lin, jac[:, 3:]], dim=1)


def add_hand_payload(env: ManagerBasedEnv, env_ids: torch.Tensor | None, asset_cfg: SceneEntityCfg,
                     mass_range: tuple[float, float], zero_prob: float, offset: tuple[float, float, float]):
    """Startup event: per env and body of asset_cfg (each arm's wrist_yaw_link, which carries its gripper), a payload
    of 0 kg with zero_prob, else U(mass_range) kg, added at offset (m, the body's frame: the pinch point): the body's
    mass grows by it, its centre of mass moves toward offset, its inertia scales with the mass. Written through
    PhysX's CPU view, as Isaac Lab's mass randomization is (too slow per reset). The arms' base controller's gravity
    offset knows the URDF's masses only: its integral and the residual carry the payload.

    It adds to the body's mass as PhysX holds it: a mass randomization of these bodies (mdp.randomize_rigid_body_mass,
    which sets default x scale) must come before it. env.hand_payload (num_envs, bodies) records the drawn payloads, and
    env.payload_com_shift_b (num_envs, the asset's bodies, 3) how far each body's centre of mass moved (its own frame):
    the arms' base controller takes it back out of PhysX's Jacobians, which follow the centre of mass, so that its
    kinematics stay the URDF's, as the deploy's (mdp.actions.IKPostureArmAction)."""
    asset = env.scene[asset_cfg.name]
    props = body_props(asset)
    ids = torch.arange(env.scene.num_envs) if env_ids is None else env_ids.cpu()
    masses, coms, inertias = props["mass"], props["com"], props["inertia"]
    point = torch.tensor(offset, dtype=masses.dtype)
    if getattr(env, "hand_payload", None) is None:
        env.hand_payload = torch.zeros(env.scene.num_envs, len(asset_cfg.body_ids), device=env.device)
    if getattr(env, "payload_com_shift_b", None) is None:
        env.payload_com_shift_b = torch.zeros(env.scene.num_envs, coms.shape[1], 3, device=env.device)
    for k, body in enumerate(asset_cfg.body_ids):
        add = torch.empty(len(ids)).uniform_(*mass_range) * (torch.rand(len(ids)) >= zero_prob).float()
        env.hand_payload[ids.to(env.device), k] = add.to(env.device)
        m0 = masses[ids, body]
        m1 = m0 + add
        com0 = coms[ids, body, :3].clone()
        coms[ids, body, :3] = (m0.unsqueeze(1) * com0 + add.unsqueeze(1) * point) / m1.unsqueeze(1)
        # exactly 0 for an empty hand, whose centre of mass the line above only rounds
        shift = torch.where(add.unsqueeze(1) > 0.0, coms[ids, body, :3] - com0, torch.zeros_like(com0))
        env.payload_com_shift_b[ids.to(env.device), body] += shift.to(env.device)
        inertias[ids, body] *= (m1 / m0).unsqueeze(1)
        masses[ids, body] = m1
    write_body_props(asset, props, ids)


class wrist_contact_forces(ManagerTermBase):
    """Interval event, every policy step (interval_range_s (0, 0), global time): the pushes of setting an object down.

    While an arm goal (not the rest pose) is held, a contact starts at rate_per_min a minute on average on one wrist
    (either, at random) and lasts U(duration_range) s or until the goal ends: a constant force in the world of
    U(force_range) N, pointing down within down_cone_deg of vertical with down_prob, else any direction. It acts at
    offset (m, the wrist_yaw_link's frame: the pinch point), applied as the body-frame force and its torque each step
    so its direction holds in the world while the wrist turns. Reset envs start with none.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self._asset = env.scene[asset_cfg.name]
        self._body_ids = self._asset.find_bodies(asset_cfg.body_names, preserve_order=True)[0]
        n, dev = env.num_envs, env.device
        self.time_left = torch.zeros(n, device=dev)
        self.active = torch.zeros(n, dtype=torch.bool, device=dev)
        self.arm = torch.zeros(n, dtype=torch.long, device=dev)
        self.force_w = torch.zeros(n, 3, device=dev)
        self._positions = torch.tensor(cfg.params["offset"], device=dev).expand(n, len(self._body_ids), 3).contiguous()
        self.started = 0  # contacts since the start

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.active[ids] = False
        self.time_left[ids] = 0.0

    def __call__(self, env: ManagerBasedEnv, env_ids, asset_cfg: SceneEntityCfg, command_name: str,
                 rate_per_min: float, duration_range: tuple[float, float], force_range: tuple[float, float],
                 down_prob: float, down_cone_deg: float, offset: tuple[float, float, float]):
        dt, dev, n = env.step_dt, env.device, env.num_envs
        term = env.command_manager.get_term(command_name)
        holding = term.arm_mode & ~term.rest_goal
        self.time_left -= dt
        self.active &= holding & (self.time_left > 0.0)
        start = ~self.active & holding & (torch.rand(n, device=dev) < rate_per_min / 60.0 * dt)
        if start.any():
            ids = start.nonzero(as_tuple=True)[0]
            k = len(ids)
            self.arm[ids] = torch.randint(len(self._body_ids), (k,), device=dev)
            self.time_left[ids] = torch.empty(k, device=dev).uniform_(*duration_range)
            # down within the cone (uniform over its cap), or uniform over the sphere
            cos_cone = torch.cos(torch.deg2rad(torch.tensor(down_cone_deg, device=dev)))
            down = torch.rand(k, device=dev) < down_prob
            cz = torch.where(down, cos_cone + (1.0 - cos_cone) * torch.rand(k, device=dev),
                             2.0 * torch.rand(k, device=dev) - 1.0)
            phi = 2.0 * torch.pi * torch.rand(k, device=dev)
            sz = torch.sqrt((1.0 - cz * cz).clamp(min=0.0))
            direction = torch.stack([sz * torch.cos(phi), sz * torch.sin(phi), torch.where(down, -cz, cz)], dim=1)
            self.force_w[ids] = direction * torch.empty(k, 1, device=dev).uniform_(*force_range)
            self.active[ids] = True
            self.started += k
        forces = torch.zeros(n, len(self._body_ids), 3, device=dev)
        on = self.active.nonzero(as_tuple=True)[0]
        if len(on) > 0:
            body = torch.as_tensor(self._body_ids, device=dev)[self.arm[on]]
            quat = lab_data(self._asset).body_quat_w[on, body]
            forces[on, self.arm[on]] = quat_apply_inverse(quat, self.force_w[on])
        self._asset.permanent_wrench_composer.set_forces_and_torques(
            forces=forces, torques=torch.zeros_like(forces), positions=self._positions,
            body_ids=torch.as_tensor(self._body_ids, device=dev), is_global=False)
