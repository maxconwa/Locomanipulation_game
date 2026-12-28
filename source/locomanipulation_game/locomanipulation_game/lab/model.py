"""The robot's drawn properties, written to and read back from the running simulation, with 2.3's meaning under both versions.

Newton (MJWarp, Steel) knows one friction per shape and per joint, PhysX two (static, dynamic). For a joint our recipe writes
the same value twice, so nothing is lost; for a shape Newton gets the static one, as our MuJoCo version (locomanipulation_mjx/randomize.py). one_friction (the env cfg's default) gives PhysX
that single value too. shape_friction gives back what the engine holds, twice in Newton."""
import torch

from .view import is_new


def _ids(asset, env_ids):
    return torch.arange(asset.num_instances, device=asset.device) if env_ids is None else torch.as_tensor(env_ids, device=asset.device)


def write_joint_friction(asset, coulomb, viscous, joint_ids, env_ids=None):
    """coulomb (N m) and viscous (N m s/rad), each (envs, joints)."""
    kw = {"joint_friction_coeff": coulomb, "joint_viscous_friction_coeff": viscous,
          "joint_ids": torch.as_tensor(joint_ids, device=asset.device), "env_ids": _ids(asset, env_ids)}
    if not is_new(asset.data):
        asset.write_joint_friction_coefficient_to_sim(joint_dynamic_friction_coeff=coulomb, **kw)
    elif hasattr(asset.data, "joint_dynamic_friction_coeff"):
        asset.write_joint_friction_coefficient_to_sim_index(joint_dynamic_friction_coeff=coulomb, **kw)
    else:
        asset.write_joint_friction_coefficient_to_sim_index(**kw)


def joint_friction(asset):
    """(coulomb, viscous), each (N, joints), as the simulation holds them."""
    t = lambda x: x.torch if hasattr(x, "torch") else x  # noqa: E731
    return t(asset.data.joint_friction_coeff), t(asset.data.joint_viscous_friction_coeff)


def _newton_friction(asset):
    """Newton's own (N, shapes) array as a tensor (writing to it changes the model), the manager, and how many times the drawn friction
    the array holds (newton.hold_friction: 2 in Steel)."""
    import warp as wp
    from isaaclab.sim import SimulationContext

    manager = SimulationContext.instance().backend_manager
    return wp.to_torch(asset.root_view.get_attribute("shape_material_mu", manager.backend.model)[:, 0]), manager, getattr(manager, "_lmg_friction_factor", None) or 1.0


def shape_friction(asset):
    """A copy on the CPU, (N, shapes, 2): static, dynamic. The order of the shapes is the engine's own."""
    if not is_new(asset.data):
        return asset.root_physx_view.get_material_properties()[..., :2].clone()
    if hasattr(asset.root_view, "get_material_properties"):
        import warp as wp

        return wp.to_torch(asset.root_view.get_material_properties())[..., :2].cpu().clone()
    held, _, factor = _newton_friction(asset)
    return (held.cpu() / factor).unsqueeze(-1).expand(-1, -1, 2).clone()


def write_shape_friction(asset, friction, env_ids=None):
    """shape_friction's tensor of every env, written for env_ids. Restitution stays."""
    ids = _ids(asset, env_ids).cpu()
    if is_new(asset.data) and not hasattr(asset.root_view, "get_material_properties"):
        from newton import ModelFlags

        held, manager, factor = _newton_friction(asset)
        held[ids.to(held.device)] = factor * friction[ids][..., 0].to(held)
        manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
        return
    if is_new(asset.data):
        import warp as wp

        full = wp.to_torch(asset.root_view.get_material_properties()).cpu().clone()
        full[ids, :, :2] = friction[ids].to(full)
        asset.root_view.set_material_properties(wp.from_torch(full.contiguous(), dtype=wp.float32), indices=wp.from_torch(ids.to(torch.int32)))
        return
    full = asset.root_physx_view.get_material_properties()
    full[ids, :, :2] = friction[ids].to(full)
    asset.root_physx_view.set_material_properties(full, ids)


def one_friction(env, env_ids):
    """Startup event after physics_material's draw: a shape has ONE friction, static and dynamic: the drawn static one. Every shape keeps
    its own draw, so the two feet (one shape each) differ: with one draw per robot both are slippery many times as often."""
    robot = env.scene["robot"]
    drawn = shape_friction(robot)
    write_shape_friction(robot, drawn[..., :1].expand_as(drawn).clone())
