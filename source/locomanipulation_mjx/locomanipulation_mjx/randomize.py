"""What main's startup events draw per env (its physics_material, masses, payloads, joint friction) as batched fields of the
MuJoCo model, and the per-reset draws of the motors' gains.

- Friction: PhysX has a static and a dynamic coefficient per collider, multiplied by the ground's 1.0; MuJoCo one per
  pair. `coefficient`: "static" holds a planted foot as PhysX does and a sliding one more, "dynamic" the reverse; env.py's
  friction="stickslip" starts from the static and gives a foot the dynamic one (`drawn["sliding"]`) while it slips. The robot's
  colliders have priority over the floor's.
- The head camera, IMU, lidar and logo (0.01 kg each in Isaac) have no mass here."""
import re

import jax
import jax.numpy as jp
import mujoco
import numpy as np

FIELDS = ("body_mass", "body_inertia", "body_ipos", "geom_friction", "dof_frictionloss", "dof_damping",
          "body_subtreemass", "body_invweight0", "dof_invweight0")


def startup(cfg: dict, m: mujoco.MjModel, n: int, seed: int, coefficient: str = "static") -> tuple[dict, dict]:
    """-> the model's batched fields (n, ...), and what was drawn: payload (n, 2) kg, friction, com_shift (n, 2, 3), sliding
    (n, ngeom): the dynamic coefficients."""
    e, rng, bodies = cfg["events"], np.random.default_rng(seed), [m.body(i).name for i in range(m.nbody)]
    mass, inertia, ipos = (np.repeat(getattr(m, f)[None], n, 0) for f in ("body_mass", "body_inertia", "body_ipos"))
    ids = lambda t: [i for i, b in enumerate(bodies) if any(re.fullmatch(p, b) for p in np.atleast_1d(e[t]["params"]["asset_cfg"]["body_names"]))]  # noqa: E731

    def set_mass(b, new):  # the inertia with it, as Isaac Lab and main's payload do
        inertia[:, b] *= (new / mass[:, b])[:, None]
        mass[:, b] = new

    p = e["add_torso_mass"]["params"]
    assert p["operation"] == "add" and e["arm_link_mass"]["params"]["operation"] == "scale"
    for b in ids("add_torso_mass"):
        set_mass(b, mass[:, b] + rng.uniform(*p["mass_distribution_params"], n))
    for b in ids("arm_link_mass"):
        set_mass(b, mass[:, b] * rng.uniform(*e["arm_link_mass"]["params"]["mass_distribution_params"], n))
    p, payload, shift = e["hand_payload"]["params"], np.zeros((n, 2)), np.zeros((n, 2, 3))
    for k, name in enumerate(p["asset_cfg"]["body_names"]):
        b = bodies.index(name)
        add = rng.uniform(*p["mass_range"], n) * (rng.random(n) >= p["zero_prob"])
        total, before = mass[:, b] + add, ipos[:, b].copy()
        ipos[:, b] = (mass[:, b, None] * before + add[:, None] * p["offset"]) / total[:, None]
        ipos[add == 0, b] = before[add == 0]
        payload[:, k], shift[:, k] = add, ipos[:, b] - before
        set_mass(b, total)
    # one of num_buckets materials per collider; make_consistent: the dynamic coefficient at most the static
    p = e["physics_material"]["params"]
    assert p["restitution_range"] == [0.0, 0.0] and p["make_consistent"]
    static, dynamic = (rng.uniform(*p[f"{k}_friction_range"], p["num_buckets"]) for k in ("static", "dynamic"))
    dynamic = np.minimum(static, dynamic)
    friction = np.repeat(m.geom_friction[None], n, 0)
    sliding = friction[:, :, 0].copy()
    robot = np.flatnonzero((m.geom_bodyid > 0) & (m.geom_contype > 0))
    bucket = rng.integers(0, p["num_buckets"], (n, len(robot)))
    friction[:, robot, 0], sliding[:, robot] = {"static": static, "dynamic": dynamic}[coefficient][bucket], dynamic[bucket]
    for g in robot:  # model.points_under_soles: a foot's points share its collider's draw
        if m.geom(g).name.startswith("sole_"):
            mesh = m.geom(f"col_{m.body(m.geom_bodyid[g]).name}").id
            friction[:, g], sliding[:, g] = friction[:, mesh], sliding[:, mesh]
    # the measured joint friction, Coulomb and viscous scaled apart
    p, loss, damping = e["joint_friction"]["params"], np.zeros((n, m.nv)), np.zeros((n, m.nv))
    for name, coulomb in p["coulomb_nm"].items():
        dof = m.joint(name).dofadr[0]
        loss[:, dof] = coulomb * rng.uniform(*p["scale_range"], n)
        damping[:, dof] = p["viscous_nms"].get(name, 0.0) * rng.uniform(*p["scale_range"], n)
    more, own = {}, cfg.get("steady", {})  # steady.py: a generator of its own, so that the draws above stay what they were
    if own:
        r = np.random.default_rng([seed, 1228])
        for key, joints in (("ankle_friction", ("ankle_pitch",)), ("leg_friction", ("hip", "knee"))):
            if key in own:
                dofs = [m.jnt_dofadr[j] for j in range(1, m.njnt) if any(x in m.joint(j).name for x in joints)]
                loss[:, dofs] *= r.uniform(*own[key], (n, 1))
        if "contact_tc" in own:
            feet = [g for g in range(m.ngeom) if bodies[m.geom_bodyid[g]].endswith("ankle_roll_link")]
            more["geom_solref"] = np.repeat(m.geom_solref[None], n, 0)
            more["geom_solref"][:, feet, 0] = r.uniform(*own["contact_tc"], (n, 1))
        if "foot_shape" in own:   # each robot's soles: their points moved in the sole's plane and lifted, the same for both feet, mirrored
            shift, lift = own["foot_shape"]
            points = {s: sorted((m.geom(g).name, g) for g in range(m.ngeom) if m.geom(g).name.startswith(f"sole_{s}_")) for s in ("left", "right")}
            if not points["left"] or len(points["left"]) != len(points["right"]):
                raise ValueError("foot_shape needs soles of points: --soles block or points")
            k = len(points["left"])
            left, right = (np.array([g for _, g in points[s]]) for s in ("left", "right"))
            mirror = [int(np.argmin(np.linalg.norm(m.geom_pos[right] * [1, -1, 1] - p, axis=1))) for p in m.geom_pos[left]]
            move = np.concatenate([r.uniform(-shift, shift, (n, k, 2)), r.uniform(0, 1, (n, k, 1)) * r.uniform(0, lift, (n, 1, 1))], -1)
            pos = np.repeat(m.geom_pos[None], n, 0)
            pos[:, left] += move
            pos[:, right[mirror]] += move * [1, -1, 1]
            more["geom_pos"] = pos
    out = {**more, "body_mass": mass, "body_inertia": inertia, "body_ipos": ipos, "geom_friction": friction,
           "dof_frictionloss": loss, "dof_damping": damping}
    # what MuJoCo derives from the masses, and scales its constraints with
    derived = {k: [] for k in FIELDS[-3:]}
    keep = {f: getattr(m, f).copy() for f in ("body_mass", "body_inertia", "body_ipos", *FIELDS[-3:])}
    d = mujoco.MjData(m)
    for i in range(n):
        m.body_mass[:], m.body_inertia[:], m.body_ipos[:] = mass[i], inertia[i], ipos[i]
        mujoco.mj_setConst(m, d)
        for k in derived:
            derived[k].append(getattr(m, k).copy())
    for f, v in keep.items():
        getattr(m, f)[:] = v
    mujoco.mj_setConst(m, d)
    out.update({k: np.stack(v) for k, v in derived.items()})
    return out, {"payload": payload, "com_shift": shift, "friction": friction[:, robot, 0], "sliding": sliding}


class MotorScales:
    """actuator_scales: per env and joint at each reset, kp and kd scaled together, all three times the motor's strength.
    The joints PhysX drives itself (the wrist rolls at 100 Hz) keep their nominal gains, as in main."""

    def __init__(self, cfg: dict, L, implicit: np.ndarray):
        p = cfg["events"]["actuator_scales"]["params"]
        self.L, self.strength = L, p["strength_range"]
        self.range = np.array([next((r for q, r in p["joint_gain_ranges"].items() if re.fullmatch(q, n)), p["gain_range"]) for n in L.joints])
        self.free = ~implicit

    def draw(self, key, n):
        a, b = jax.random.split(key)
        shape = (n, len(self.L.joints))
        gain = jax.random.uniform(a, shape, minval=self.range[:, 0], maxval=self.range[:, 1])
        strength = jax.random.uniform(b, shape, minval=self.strength[0], maxval=self.strength[1])
        gain, strength = jp.where(self.free, gain, 1.0), jp.where(self.free, strength, 1.0)
        return {"kp": self.L.kp * gain * strength, "kd": self.L.kd * gain * strength, "effort": self.L.effort * strength}
