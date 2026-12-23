"""Self-contacts of the same poses in PhysX and in MuJoCo with the same colliders (CPU, one thread, no simulator).

    python source/locomanipulation_mjx/scripts/compare_contacts.py <contacts.npz>

contacts.npz is record_contacts.py's: q (poses, joints), force (poses, links, links) in N,
upper triangle, joint_names, link_names, colliders. Each pose floats; a pair counts above 0.1 N after
one 10 ms step, the task's threshold. The same is done here, and each pair's penetration at the pose itself is kept:
a disagreement a few mm deep is the hulls' difference, a deep one is a wrong or missing collider."""
import argparse
from collections import Counter

import mujoco
import numpy as np

from locomanipulation_mjx import model

THRESHOLD = 0.1  # N, rewards.*.self_collision's


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    data = np.load(a.npz, allow_pickle=True)
    poses, force = data["q"][: a.limit], data["force"][: a.limit]
    links = [model.mjcf_name(str(n)) for n in data["link_names"]]
    index = {n: i for i, n in enumerate(links)}

    m = model.spec(model.OF_CFG[str(data["colliders"]) if "colliders" in data else "old"]).compile()
    m.opt.timestep = 0.01
    d = mujoco.MjData(m)
    cols = [m.joint(str(n)).qposadr[0] for n in data["joint_names"]]
    missing = set(links) - {m.body(m.geom_bodyid[g]).name for g in range(m.ngeom) if m.geom_contype[g]}
    assert not missing, f"links without a collider here: {missing}"

    ours = np.zeros_like(force)
    depth = np.full(force.shape, -np.inf)  # m, positive: overlapping
    wrench = np.zeros(6)

    def pairs():
        for k in range(d.ncon):
            c = d.contact[k]
            i, j = sorted(index.get(m.body(m.geom_bodyid[g]).name, -1) for g in c.geom)
            if i >= 0:
                yield k, c, i, j

    for n, q in enumerate(poses):
        mujoco.mj_resetData(m, d)
        d.qpos[:7] = [0, 0, 3, 1, 0, 0, 0]
        d.qpos[cols] = q
        mujoco.mj_forward(m, d)
        for k, c, i, j in pairs():
            depth[n, i, j] = max(depth[n, i, j], -c.dist)
            mujoco.mj_contactForce(m, d, k, wrench)
            ours[n, i, j] += np.linalg.norm(wrench[:3])

    upper = np.triu(np.ones(force.shape[1:], bool), 1)
    px, mj = (force > THRESHOLD) & upper, (ours > THRESHOLD) & upper
    both, only_px, only_mj = px & mj, px & ~mj, mj & ~px
    print(f"{len(poses)} poses; with a self-contact: PhysX {px.any((1, 2)).mean():.1%}, MuJoCo {mj.any((1, 2)).mean():.1%};"
          f" same verdict per pose {(px.any((1, 2)) == mj.any((1, 2))).mean():.2%}")
    print(f"pairs: both {both.sum()}, only PhysX {only_px.sum()}, only MuJoCo {only_mj.sum()}")

    def names(mask):
        return ", ".join(f"{links[i]}-{links[j]} {c}" for (i, j), c in Counter(map(tuple, np.argwhere(mask)[:, 1:])).most_common(8))

    if only_px.any():
        print("only PhysX:", names(only_px))
        print("  its force there, N, median / max:", np.round([np.median(force[only_px]), force[only_px].max()], 1))
    if only_mj.any():
        mm = 1e3 * depth[only_mj]
        print("only MuJoCo:", names(only_mj))
        print("  penetration there, mm, median / 90 % / max:", np.round([np.median(mm), np.percentile(mm, 90), mm.max()], 1))
    if both.any():
        r = np.corrcoef(np.log(force[both]), np.log(ours[both]))[0, 1]
        print(f"force where both, N, median: PhysX {np.median(force[both]):.0f}, MuJoCo {np.median(ours[both]):.0f};"
              f" log correlation {r:.2f}")


if __name__ == "__main__":
    main()
