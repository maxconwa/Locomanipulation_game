"""Left-right mirroring: the joint map from the model's axes, checked by forward kinematics."""

import mirror
import numpy as np


def test_map_pairs_and_signs(h12):
    """Pitch joints keep their sign, roll and yaw joints flip, and left pairs with right."""
    partner, sign = mirror.mirror_map(h12)
    names = h12.joint_names
    for i, n in enumerate(names):
        assert names[partner[i]] == mirror.partner_name(n)
        expected = 1.0 if ("pitch" in n or n.endswith("knee_joint") or n.endswith("elbow_joint")) else -1.0
        assert sign[i] == expected, n


def test_involution(h12, walk_clip):
    """Mirroring twice gives the clip back."""
    twice = mirror.mirror_clip(mirror.mirror_clip(walk_clip, h12), h12)
    for k in ("root_pos", "root_quat", "joint_pos"):
        assert np.allclose(twice[k], walk_clip[k])


def test_bodies_are_reflected(h12, walk_clip):
    """Every body of the mirrored clip sits at the reflection of its partner body in the original."""
    m = mirror.mirror_clip(walk_clip, h12)
    xa, ra = h12.fk(walk_clip["root_pos"], walk_clip["root_quat"], h12.to_model_order(walk_clip))
    xb, rb = h12.fk(m["root_pos"], m["root_quat"], h12.to_model_order(m))
    for b, name in enumerate(h12.body_names):
        if b == 0:
            continue
        p = h12.body_names.index(mirror.partner_name(name))
        assert np.allclose(xb[:, b], xa[:, p] * [1, -1, 1], atol=1e-6), name
        assert np.allclose(rb[:, b], mirror.M @ ra[:, p] @ mirror.M, atol=1e-6), name


def test_feet_stay_on_floor_and_joints_in_limits(h12, walk_clip):
    """The mirrored walk has the same foot heights and stays inside the joint ranges."""
    m = mirror.mirror_clip(walk_clip, h12)
    fa, _, _ = h12.clip_lowest(walk_clip)
    fb, _, _ = h12.clip_lowest(m)
    assert np.allclose(fa, fb, atol=1e-6)
    q = h12.to_model_order(m)
    assert (q >= h12.lower - 1e-9).all() and (q <= h12.upper + 1e-9).all()


def test_limits_map_onto_each_other(h12):
    """Each joint's range maps onto its partner's range under the mirror map."""
    partner, sign = mirror.mirror_map(h12)
    for i in range(len(h12.joint_names)):
        lo, hi = sorted(sign[i] * np.array([h12.lower[partner[i]], h12.upper[partner[i]]]))
        assert np.isclose(lo, h12.lower[i]) and np.isclose(hi, h12.upper[i]), h12.joint_names[i]


def test_velocity_commands_mirror(h12, walk_clip):
    """The mirrored clip's commands are (vx, -vy, -wz)."""
    import select_clips

    a = select_clips.clip_commands(walk_clip)
    b = select_clips.clip_commands(mirror.mirror_clip(walk_clip, h12))
    assert np.allclose(b, a * [1, -1, -1], atol=1e-9)
