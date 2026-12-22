"""The contact forces main's sensors give, from MuJoCo Warp's contact list (one list for all envs): each foot's net force,
the pelvis's from anything but the robot, and the net force between every two links that have colliders."""
import jax.numpy as jp
import mujoco
import numpy as np


class Contacts:
    def __init__(self, m: mujoco.MjModel, links: list[str], pairs: list[tuple[str, str]], feet: list[str], pelvis: str = "pelvis"):
        self.elliptic = m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
        body = [m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]
        index = {n: i for i, n in enumerate(links)}
        self.link = np.array([index.get(b, -1) for b in body])       # -1: the world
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
        for side, sign in ((0, -1.0), (1, 1.0)):
            f, i = sign * force, feet[:, side]
            out = out.at[world, i].add(jp.where((live & (i >= 0))[:, None], f, 0.0))
            outer = live & (links[:, side] == self.pelvis) & (links[:, 1 - side] < 0)
            ground = ground.at[world].add(jp.where(outer[:, None], f, 0.0))
        k = jp.asarray(self.pair)[links[:, 0], links[:, 1]]
        # one direction per pair: from the lower link index to the higher
        turn = jp.where(links[:, 0] <= links[:, 1], 1.0, -1.0)[:, None]
        pairs = jp.zeros((n, self.n_pairs, 3), force.dtype).at[world, k].add(jp.where((live & (k >= 0))[:, None], turn * force, 0.0))
        return out, ground, jp.linalg.norm(pairs, axis=-1)
