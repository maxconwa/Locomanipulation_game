"""Isaac Lab 3.x with Newton's MJWarp solver: joint stops and joint speed limits as in our MuJoCo version (locomanipulation_mjx).

Isaac's default limit stiffness and damping give stops with a damping ratio near 0.1, and MuJoCo has no joint speed limit: at 100 Hz
a wrist (0.003 to 0.0075 kg m^2 of armature, 19 N m) can swing between its stops, faster each time, until its state is no longer
finite. No effect under 2.3, nor in PhysX or Steel.

What differs from PhysX, which limits the speed inside its solver: the cut comes after the solve, without a reaction on the other joints
or the pelvis, so a step that cuts doesn't keep the momentum. locomanipulation_mjx/DIFFERENCES.md ("Joint speed limits") has numbers: 40 N m held on
one ankle in free flight for 0.1 s turn the shin at 3.6 rad/s, against 0.5 with a joint impulse that keeps it. solref 0.02 is two physics
steps at 100 Hz, the least MuJoCo recommends: look at it again with another step."""
import warp as wp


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


def firm_joints(manager):
    """MuJoCo's own stops (solref 0.02, 1.0) and the hinges' speeds cut to their limits after each MuJoCo step."""
    import newton

    model = manager.backend.model
    model.joint_limit_ke.zero_()  # Newton then writes MuJoCo's default solref
    model.joint_limit_kd.zero_()
    manager.add_model_change(newton.ModelFlags.JOINT_DOF_PROPERTIES)

    def cap(contacts, observables, state, dt):
        wp.launch(_cap, dim=model.joint_count, device=model.device,
                  inputs=[model.joint_type, model.joint_q_start, model.joint_qd_start, model.joint_velocity_limit, dt,
                          int(newton.JointType.REVOLUTE)], outputs=[state.joint_q, state.joint_qd])
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)  # the links follow the joints

    manager.register_post_solver_substep_callback(cap)


def held(mu, body, factor: float):
    """Newton's friction per shape (a tensor, changed in place): the ground 0, every shape of a robot factor times its own."""
    mu[body >= 0] *= factor
    mu[body < 0] = 0.0


def hold_friction(manager, factor: float):
    """PhysX multiplies a shape's friction by the ground's 1.0. MJWarp takes the larger of the two and Steel their mean: with no friction in
    the ground a foot has its own again. lab/model.py reads and writes the drawn values. Two links of a robot have twice theirs in Steel."""
    import newton

    if getattr(manager, "_lmg_friction_factor", None) is not None:
        raise RuntimeError("hold_friction runs once")
    model = manager.backend.model
    held(wp.to_torch(model.shape_material_mu), wp.to_torch(model.shape_body), factor)
    manager._lmg_friction_factor = factor
    manager.add_model_change(newton.ModelFlags.SHAPE_PROPERTIES)
