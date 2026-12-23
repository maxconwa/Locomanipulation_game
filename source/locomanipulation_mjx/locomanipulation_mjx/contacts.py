"""The contact forces main's sensors give, from MuJoCo Warp's contact list (one list for all envs): each foot's net force,
the pelvis's from anything but the robot, and the net force between every two links that have colliders."""
import jax.numpy as jp
import mujoco
import numpy as np

CONE = int(mujoco.mjtConstraintState.mjCNSTRSTATE_CONE)  # a contact whose friction is at its limit: it slides


class Contacts:
    def __init__(self, m: mujoco.MjModel, links: list[str], pairs: list[tuple[str, str]], feet: list[str], pelvis: str = "pelvis"):
        self.memory = max(1, round(0.1 / m.opt.timestep))  # MuJoCo steps
        self.elliptic = m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
        body = [m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]
        index = {n: i for i, n in enumerate(links)}
        self.link = np.array([index.get(b, -1) for b in body])       # -1: the world
        self.floor = np.array([m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE for g in range(m.ngeom)])
        self.outside = np.array([b == "world" for b in body])  # not the robot's
        self.foot = np.array([feet.index(b) if b in feet else -1 for b in body])
        self.pelvis, self.n_pairs = index[pelvis], len(pairs)
        self.pair = np.full((len(links) + 1, len(links) + 1), -1)
        for k, (a, b) in enumerate(pairs):
            self.pair[index[a], index[b]] = self.pair[index[b], index[a]] = k

    def __call__(self, d, n: int):
        """d: the batched mjx.Data after a step. -> feet (n, 2, 3), pelvis (n, 3), pairs (n, P) as magnitudes; N."""
        c = d._impl
        world, geom, row, dim = c.contact__worldid, c.contact__geom, c.contact__efc_address[:, 0], c.contact__dim
        live = (jp.arange(world.shape[0]) < c.nacon.reshape(-1)[0]) & (row >= 0) & (dim >= 3)
        world, row = jp.where(live, world, 0), jp.where(live, row, 0)
        top = c.efc__force.shape[1] - 1
        if self.elliptic:  # a row per direction
            rows = jp.clip(c.contact__efc_address[:, :3], 0, top)
            force = c.efc__force[world[:, None], rows] * (live[:, None] & (c.contact__efc_address[:, :3] >= 0))
        else:  # a row per edge of the pyramid
            edge = c.efc__force[world[:, None], jp.minimum(row[:, None] + jp.arange(4), top)] * live[:, None]
            mu = c.contact__friction[:, :2]
            force = jp.stack([edge.sum(1), mu[:, 0] * (edge[:, 0] - edge[:, 1]), mu[:, 1] * (edge[:, 2] - edge[:, 3])], 1)
        force = jp.einsum("kij,ki->kj", c.contact__frame.reshape(-1, 3, 3), force)  # world, on the second geom
        geom = jp.where(live[:, None], geom, 0)
        links, feet = jp.asarray(self.link)[geom], jp.asarray(self.foot)[geom]
        out, ground = jp.zeros((n, 2, 3), force.dtype), jp.zeros((n, 3), force.dtype)
        world_geom = jp.asarray(self.outside)[geom]
        for side, sign in ((0, -1.0), (1, 1.0)):
            f, i = sign * force, feet[:, side]
            out = out.at[world, i].add(jp.where((live & (i >= 0))[:, None], f, 0.0))
            outer = live & (links[:, side] == self.pelvis) & world_geom[:, 1 - side]
            ground = ground.at[world].add(jp.where(outer[:, None], f, 0.0))
        k = jp.asarray(self.pair)[links[:, 0], links[:, 1]]
        # one direction per pair: from the lower link index to the higher
        turn = jp.where(links[:, 0] <= links[:, 1], 1.0, -1.0)[:, None]
        pairs = jp.zeros((n, self.n_pairs, 3), force.dtype).at[world, k].add(jp.where((live & (k >= 0))[:, None], turn * force, 0.0))
        return out, ground, jp.linalg.norm(pairs, axis=-1)

    def slipping(self, d, was):
        """d: the batched mjx.Data after a step, elliptic cone; was: its last answer. -> (n, 2) ints, over 0: the foot slips,
        i.e. the floor contacts that carry most of its load needed all the friction their coefficient gives. The solver's own
        verdict, on forces: the slow creep of a foot that holds doesn't count, at any load. A sliding contact hops in MuJoCo,
        so a foot without load still slips for 0.1 s; off the floor for longer it has taken a step, and lands holding."""
        c = d._impl
        world, geom, row = c.contact__worldid, c.contact__geom, c.contact__efc_address[:, 0]
        live = (jp.arange(world.shape[0]) < c.nacon.reshape(-1)[0]) & (row >= 0) & (c.contact__dim >= 3)
        world, row, geom = jp.where(live, world, 0), jp.where(live, row, 0), jp.where(live[:, None], geom, 0)
        feet, floor = jp.asarray(self.foot)[geom], jp.asarray(self.floor)[geom]
        foot, live = feet.max(1), live & (feet.max(1) >= 0) & floor.any(1)
        load = jp.where(live, c.efc__force[world, row], 0.0)
        signed = jp.where(c.efc__state[world, row] == CONE, load, -load)
        signed = jp.zeros(was.shape, load.dtype).at[world, foot].add(signed)
        return jp.where(signed == 0.0, jp.maximum(was - 1, 0), jp.where(signed > 0.0, self.memory, 0))

    def with_slip(self, mx, sliding, slipping):
        """mx, batched, with the coefficients `sliding` (n, ngeom) on the feet that slip."""
        now = jp.where((slipping[:, self.foot] > 0) & (self.foot >= 0), sliding, mx.geom_friction[:, :, 0])
        return mx.tree_replace({"geom_friction": mx.geom_friction.at[:, :, 0].set(now)})
