"""Isaac Lab 3.x with Newton's MJWarp solver: joint stops and joint speed limits as in our MuJoCo version (locomanipulation_mjx).

Isaac's default limit stiffness and damping give stops with a damping ratio near 0.1, and MuJoCo has no joint speed limit: at 100 Hz
a wrist (0.003 to 0.0075 kg m^2 of armature, 19 N m) can swing between its stops, faster each time, until its state is no longer
finite. No effect under 2.3, nor in PhysX or Steel.

What differs from PhysX, which limits the speed inside its solver: the cut comes after the solve, without a reaction on the other joints
or the pelvis, so a step that cuts doesn't keep the momentum. locomanipulation_mjx/DIFFERENCES.md ("Joint speed limits") has numbers: 40 N m held on
one ankle in free flight for 0.1 s turn the shin at 3.6 rad/s, against 0.5 with a joint impulse that keeps it. solref 0.02 is two physics
steps at 100 Hz, the least MuJoCo recommends: look at it again with another step."""
import warp as wp

from .view import is_new


@wp.kernel
def _cap(kind: wp.array[int], q_start: wp.array[int], v_start: wp.array[int], limit: wp.array[float], dt: float, revolute: int,
         q: wp.array[float], v: wp.array[float]):
    j = wp.tid()
    if kind[j] != revolute:
        return
    i = v_start[j]
    speed, most = v[i], limit[i]
    if not wp.isfinite(speed) or most <= 0.0 or wp.abs(speed) <= most:  # a non-finite speed stays for the env to see
        return
    capped = wp.clamp(speed, -most, most)
    q[q_start[j]] = q[q_start[j]] - dt * (speed - capped)  # as if the step had integrated the capped speed
    v[i] = capped


def firm_joints(asset) -> bool:
    """Once, after the joints' limits are written: MuJoCo's own stops (solref 0.02, 1.0) and every hinge's speed cut to its limit after
    each MuJoCo step. -> whether the engine is MJWarp and it was done."""
    if not is_new(asset.data):
        return False
    from isaaclab.sim import SimulationContext

    manager = SimulationContext.instance().backend_manager
    backend = getattr(manager, "backend", None)
    if type(getattr(backend, "solver", None)).__name__ not in ("SolverMuJoCo", "MJWarpSolver"):
        return False
    import newton

    model = backend.model
    model.joint_limit_ke.zero_()  # Newton then writes MuJoCo's default solref
    model.joint_limit_kd.zero_()
    manager.add_model_change(newton.ModelFlags.JOINT_DOF_PROPERTIES)

    def cap(contacts, observables, state, dt):
        wp.launch(_cap, dim=model.joint_count, device=model.device,
                  inputs=[model.joint_type, model.joint_q_start, model.joint_qd_start, model.joint_velocity_limit, dt,
                          int(newton.JointType.REVOLUTE)], outputs=[state.joint_q, state.joint_qd])
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)  # the links follow the joints

    manager.register_post_solver_substep_callback(cap)
    return True


def apart_from_ground(body: list, label: list) -> list:
    """(ground shape, foot mesh) index pairs that shall not meet: the ground (body < 0) meets a foot's sole points. The mesh still meets
    every link, the other foot too."""
    ground = [i for i, b in enumerate(body) if b < 0]
    meshes = [i for i, (b, name) in enumerate(zip(body, label)) if b >= 0 and "ankle_roll_link/" in name and "/sole_" not in name]
    return [(g, m) for g in ground for m in meshes]


def soles_meet_ground():
    """Before Newton's model is finalized: the ground meets usd.soles' points and not the foot's mesh. Called at each spawn, done once."""
    from isaaclab.physics import PhysicsEvent
    from isaaclab.sim import SimulationContext

    manager = SimulationContext.instance().backend_manager
    if getattr(manager, "_lmg_soles", None) is not None:
        return

    def at_init(_payload):
        b = manager.builder
        pairs = apart_from_ground(b.shape_body, b.shape_label)
        meshes, points = len({m for _, m in pairs}), sum("/sole_" in x for x in b.shape_label)
        if not meshes or points != 6 * meshes:
            raise RuntimeError(f"{meshes} foot meshes and {points} sole points in Newton's model")
        for pair in pairs:
            b.add_shape_collision_filter_pair(*pair)

    manager._lmg_soles = manager.register_callback(at_init, PhysicsEvent.MODEL_INIT, wrap_weak_ref=False)


def feet_and_ground(mu, body, label, factor: float):
    """Newton's friction per shape (a tensor, changed in place): every shape of a foot gets the value of that foot's first one, the ground 0,
    every shape of a robot factor times its own."""
    feet = [i for i, name in enumerate(label) if "ankle_roll_link/" in name]
    first = {}
    for i in feet:
        first.setdefault(int(body[i]), i)
    mu[feet] = mu[[first[int(body[i])] for i in feet]]
    mu[body >= 0] *= factor
    mu[body < 0] = 0.0


def foot_friction(env, env_ids):
    """Startup event, Newton only, after physics_material's draw: a foot has one friction, and on the ground its own, as in PhysX (which
    multiplies it by the ground's 1.0). MJWarp takes the larger of two frictions, so the ground gets 0; Steel their mean, so its robots also
    hold twice their value (lab/model.py reads and writes the drawn one). Between two links of a robot
    PhysX averages the two drawn values, MJWarp takes the larger, and Steel has twice their mean."""
    import newton

    manager = env.sim.backend_manager
    if getattr(manager, "_lmg_friction_factor", None) is not None:
        raise RuntimeError("foot_friction runs once, at startup")
    model = manager.backend.model
    factor = {"SolverMuJoCo": 1.0, "MJWarpSolver": 1.0, "SolverSteel": 2.0, "SteelSolver": 2.0}[type(manager.backend.solver).__name__]
    feet_and_ground(wp.to_torch(model.shape_material_mu), wp.to_torch(model.shape_body), [str(x) for x in model.shape_label], factor)
    manager._lmg_friction_factor = factor
    manager.add_model_change(newton.ModelFlags.SHAPE_PROPERTIES)


def settings(env_cfg):
    """What an env config needs for MJWarp and Steel, beside the engine's own settings (scripts/skrl/launch.py)."""
    from isaaclab.managers import EventTermCfg

    env_cfg.scene.robot.spawn.soles = "points"
    env_cfg.events.foot_friction = EventTermCfg(func=foot_friction, mode="startup")
