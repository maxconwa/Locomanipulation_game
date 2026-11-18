"""The model's limits: the shoulder-roll patch and its in-memory twin, golem_safety's table, the tool frame."""

import os
import pathlib
import re
import subprocess
import xml.etree.ElementTree as ET

import gmr_patch
import golem_h12
import h12kin
import mujoco
import numpy as np
import pytest

# A GOLEM checkout: $GOLEM_DIR, default ~/GOLEM (as h12_train's tests).
GOLEM_SAFETY = pathlib.Path(os.environ.get("GOLEM_DIR", "~/GOLEM")).expanduser() / "core_ws/src/golem_safety"
# h12_train's H1-2 MJCF, wherever its package keeps it.
MAGPIE_XML = next(iter(sorted((h12kin.REPO_ROOT / "h12_train" / "src").rglob("h1_2_magpie.xml"))), None)
needs_magpie = pytest.mark.skipif(MAGPIE_XML is None, reason="h12_train's h1_2_magpie.xml not found")


@pytest.fixture
def gmr_copy(tmp_path):
    """Return a GMR root in tmp_path holding GMR's committed (unpatched) H1-2 MJCF, meshes linked."""
    xml = subprocess.run(
        ["git", "-C", str(gmr_patch.GMR_ROOT), "show", f"HEAD:{gmr_patch.GMR_XML_REL.as_posix()}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    d = tmp_path / "gmr" / gmr_patch.GMR_XML_REL.parent
    d.mkdir(parents=True)
    (d / gmr_patch.GMR_XML_REL.name).write_text(xml)
    (d / "meshes").symlink_to(gmr_patch.GMR_ROOT / gmr_patch.GMR_XML_REL.parent / "meshes")
    return tmp_path / "gmr"


def test_gmr_working_tree_has_the_patch():
    """GMR's working tree has the URDF shoulder-roll limits the retarget stage needs (the message says how)."""
    msg = gmr_patch.problem()
    if msg:
        pytest.fail(msg, pytrace=False)


def test_patch_check_and_idempotent_apply(gmr_copy):
    """An unpatched MJCF is reported with the exact git command; apply patches it once and then is a no-op."""
    msg = gmr_patch.problem(gmr_copy)
    assert f"git -C {gmr_copy} apply {gmr_patch.PATCH}" in msg and "0.38" in msg
    with pytest.raises(RuntimeError, match="Apply the patch"):
        gmr_patch.require(gmr_copy)
    assert gmr_patch.apply(gmr_copy) == ""
    assert gmr_patch.problem(gmr_copy) == ""
    assert gmr_patch.apply(gmr_copy) == ""
    gmr_patch.require(gmr_copy)


def test_patch_that_does_not_apply_is_reported(gmr_copy):
    """An MJCF the patch does not fit gives an error naming the ranges to set by hand."""
    xml = gmr_copy / gmr_patch.GMR_XML_REL
    xml.write_text(xml.read_text().replace('range="-0.38 3.4"', 'range="-0.30 3.4"'))
    assert "does not apply" in gmr_patch.apply(gmr_copy)


def test_in_memory_limits_equal_the_patched_file(gmr_copy):
    """h12kin's model of the unpatched MJCF equals the patched MJCF compiled as is: ranges, bodies and FK."""
    xml = gmr_copy / gmr_patch.GMR_XML_REL
    ours = h12kin.load_model(xml)
    assert gmr_patch.apply(gmr_copy) == ""
    patched = mujoco.MjModel.from_xml_path(str(xml))
    for field in ("jnt_range", "jnt_axis", "qpos0", "body_pos", "body_quat", "geom_size", "geom_pos"):
        assert np.array_equal(getattr(ours, field), getattr(patched, field)), field
    rng = np.random.default_rng(0)
    da, db = mujoco.MjData(ours), mujoco.MjData(patched)
    for _ in range(20):
        q = patched.qpos0.copy()
        q[7:] = rng.uniform(patched.jnt_range[1:, 0], patched.jnt_range[1:, 1])
        da.qpos[:], db.qpos[:] = q, q
        mujoco.mj_kinematics(ours, da)
        mujoco.mj_kinematics(patched, db)
        assert np.array_equal(da.xpos, db.xpos)


def test_model_shoulder_roll_is_the_urdf_limit(h12):
    """The model's shoulder-roll ranges are the URDF's, narrower inward than golem_safety's table."""
    urdf = ET.parse(h12kin.URDF).getroot()
    for name, rng in gmr_patch.SHOULDER_ROLL_RANGES.items():
        i = h12.joint_names.index(name)
        assert (h12.lower[i], h12.upper[i]) == rng
        lim = next(j for j in urdf.iter("joint") if j.get("name") == name).find("limit")
        assert (float(lim.get("lower")), float(lim.get("upper"))) == rng
        lo, hi = golem_h12.JOINTS[name][:2]
        assert lo < rng[0] or hi > rng[1]


@needs_magpie
def test_golem_table_matches_h12_train_mjcf():
    """golem_h12's ranges equal h12_train's H1-2 MJCF ranges, which training clips targets to."""
    spec = mujoco.MjSpec.from_file(str(MAGPIE_XML))
    ranges = {j.name: tuple(j.range) for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_HINGE}
    assert set(ranges) == set(golem_h12.JOINTS)
    for name, (lo, hi, _) in golem_h12.JOINTS.items():
        assert ranges[name] == pytest.approx((lo, hi), abs=1e-9), name


def test_golem_table_matches_urdf_velocities(h12):
    """golem_h12's velocities equal the URDF's, so the estop rule differs from the URDF rule only by its ratios."""
    assert np.array_equal(h12.vel_limit, [golem_h12.JOINTS[n][2] for n in h12.joint_names])


@pytest.mark.skipif(not GOLEM_SAFETY.exists(), reason=f"no GOLEM checkout at {GOLEM_SAFETY} (set GOLEM_DIR)")
def test_golem_table_matches_golem_safety():
    """golem_h12 is robots/h12.yaml's joint table and relax_safety_split's clip offset and estop ratios."""
    table = (GOLEM_SAFETY / "robots/h12.yaml").read_text()
    row = re.compile(r"\{name: (\w+), slot: \d+, position: \[([-\d.e]+), ([-\d.e]+)\], velocity: ([\d.]+),")
    joints = {m[1]: (float(m[2]), float(m[3]), float(m[4])) for m in row.finditer(table)}
    assert joints == golem_h12.JOINTS
    cfg = (GOLEM_SAFETY / "config/h12/relax_safety_split.yaml").read_text()
    clip = cfg[cfg.index("  clip:") : cfg.index("  estop:")]
    assert float(re.search(r"position_offset: ([\d.]+)", clip)[1]) == golem_h12.CLIP_POSITION_OFFSET
    estop = cfg[cfg.index("  estop:") :]
    vel = estop[estop.index("velocity_ratio:") : estop.index("torque_ratio:")]
    ratios = {m[2]: float(m[1]) for m in re.finditer(r"- ([\d.]+) # (\w+)", vel)}
    assert ratios == golem_h12.ESTOP_VELOCITY_RATIO


def test_estop_velocities():
    """golem_safety's estop speeds: shoulders 9, knees 14, hips and torso 23, ankles 27 rad/s."""
    v = dict(zip(golem_h12.JOINTS, golem_h12.estop_velocity(list(golem_h12.JOINTS))))
    assert v["left_shoulder_roll_joint"] == 9.0 and v["right_knee_joint"] == 14.0
    assert v["left_hip_pitch_joint"] == 23.0 and v["torso_joint"] == 23.0
    assert v["left_ankle_pitch_joint"] == 27.0 and v["right_ankle_roll_joint"] == 27.0


@needs_magpie
def test_tool_frame_is_the_magpie_grasp_site(h12):
    """The tool frame is h12_train's <side>_grasp_frame site, and tool_positions_pelvis puts it in the pelvis frame."""
    spec = mujoco.MjSpec.from_file(str(MAGPIE_XML))
    for side in ("left", "right"):
        site = spec.site(f"{side}_grasp_frame")
        assert site.parent.name == f"{side}_wrist_yaw_link"
        assert np.allclose(site.pos, h12kin.TOOL_OFFSET) and np.allclose(site.quat, [1, 0, 0, 0])
    magpie = spec.compile()
    rng = np.random.default_rng(1)
    n = 10
    q = rng.uniform(h12.lower, h12.upper, (n, len(h12.joint_names)))
    pos = rng.normal(size=(n, 3))
    quat = rng.normal(size=(n, 4))
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    xpos, xmat = h12.fk(pos, quat, q)
    ours = h12.tool_positions_pelvis(xpos, xmat)
    d = mujoco.MjData(magpie)
    adr = [magpie.jnt_qposadr[magpie.joint(name).id] for name in h12.joint_names]
    for t in range(n):
        d.qpos[:7] = np.r_[pos[t], quat[t]]
        d.qpos[adr] = q[t]
        mujoco.mj_kinematics(magpie, d)
        pelvis = magpie.body("pelvis").id
        for s, side in enumerate(("left", "right")):
            world = d.site(f"{side}_grasp_frame").xpos
            expected = d.xmat[pelvis].reshape(3, 3).T @ (world - d.xpos[pelvis])
            assert np.allclose(ours[t, s], expected, atol=1e-9)
