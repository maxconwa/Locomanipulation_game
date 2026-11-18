"""Load the H1-2 model, run its forward kinematics on clips, and read and write clips.

Shared by every stage of the AMASS pipeline. The model is GMR's
`assets/unitree_h1_2/h1_2_handless.xml` (the file GMR's `unitree_h1_2` retargets
to): the same 27 joints, in the same order, with the same axes and zero pose as
GOLEM's `CL_Assets/mujoco_assets/h1_2_handless.xml`. Its shoulder-roll ranges are set
in memory to the H1-2 URDF's (0.19 rad inward, `gmr_patch.SHOULDER_ROLL_RANGES`; GMR's
file and golem_safety's joint table allow 0.38), the ranges the retarget stage uses
through `patches/gmr_h1_2_shoulder_roll_urdf_limit.patch`, so this module works on a
clean GMR checkout and gives the same model as the patched file. Joint velocity limits
come from CL_Assets' H1-2 URDF (`ros_assets/h1_2_handless.urdf`), by joint name;
golem_safety's position-target range and estop velocities from `golem_h12`.

The kinematic clip (one `.npz`, `docs/supermimic/plan.md`): `fps` scalar,
`root_pos` (T, 3) m world z-up, `root_quat` (T, 4) wxyz world, `joint_names` (N,)
str, `joint_pos` (T, N) rad.
"""

import os
import pathlib
import xml.etree.ElementTree as ET

import gmr_patch
import golem_h12
import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL_XML = REPO_ROOT / "third_party" / "GMR" / "assets" / "unitree_h1_2" / "h1_2_handless.xml"
URDF = REPO_ROOT / "third_party" / "CL_Assets" / "ros_assets" / "h1_2_handless.urdf"
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
# Links at the ankle whose geometry belongs to the foot for ground-contact purposes.
ANKLE_BODIES = FOOT_BODIES + ("left_ankle_pitch_link", "right_ankle_pitch_link")
# Shin links whose lower end reaches the ankle: for floor contact only the knee end
# counts, the hull points above this z in the link frame (m; the shin is 0.4 m long).
KNEE_BODIES = ("left_knee_link", "right_knee_link")
KNEE_REGION_Z = -0.15
CLIP_KEYS = ("fps", "root_pos", "root_quat", "joint_names", "joint_pos")
# The Magpie tool frame: h12_train's h1_2_magpie.xml site <side>_grasp_frame, m in the
# <side>_wrist_yaw_link frame (CL_Assets h1_2_magpie.xml's grasp frame).
TOOL_BODIES = ("left_wrist_yaw_link", "right_wrist_yaw_link")
TOOL_OFFSET = np.array([0.231991, 0.0, 0.000625])


def xyzw_to_wxyz(q):
    """Return quaternions (..., 4) reordered from xyzw to wxyz."""
    return np.asarray(q)[..., [3, 0, 1, 2]]


def wxyz_to_xyzw(q):
    """Return quaternions (..., 4) reordered from wxyz to xyzw."""
    return np.asarray(q)[..., [1, 2, 3, 0]]


def continuous_quats(q):
    """Return unit quaternions (T, 4) with signs flipped so neighbours have q.q_prev >= 0."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    out = q.copy()
    for t in range(1, len(out)):
        if np.dot(out[t], out[t - 1]) < 0.0:
            out[t] = -out[t]
    return out


def slerp(a, b, blend):
    """Return the per-row spherical interpolation of wxyz quaternions a, b (T, 4) at blend (T,)."""
    dot = np.sum(a * b, axis=-1)
    b = np.where(dot[:, None] < 0.0, -b, b)
    dot = np.abs(dot)
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    sin = np.sin(theta)
    small = sin < 1e-6
    safe = np.where(small, 1.0, sin)
    wa = np.where(small, 1.0 - blend, np.sin((1.0 - blend) * theta) / safe)
    wb = np.where(small, blend, np.sin(blend * theta) / safe)
    q = wa[:, None] * a + wb[:, None] * b
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def save_clip(path, fps, root_pos, root_quat, joint_names, joint_pos):
    """Write a kinematic clip atomically (a temporary file renamed into place)."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        np.savez(
            f,
            fps=np.float64(fps),
            root_pos=np.asarray(root_pos, dtype=np.float64),
            root_quat=np.asarray(root_quat, dtype=np.float64),
            joint_names=np.asarray(list(joint_names), dtype=str),
            joint_pos=np.asarray(joint_pos, dtype=np.float64),
        )
    os.replace(tmp, path)


def load_clip(path):
    """Return a clip as a dict of arrays (`fps` a float, `joint_names` a list of str)."""
    with np.load(path, allow_pickle=False) as z:
        clip = {k: z[k] for k in CLIP_KEYS}
    clip["fps"] = float(clip["fps"])
    clip["joint_names"] = [str(n) for n in clip["joint_names"]]
    return clip


def slice_clip(clip, start, end):
    """Return frames [start, end) of a clip."""
    out = dict(clip)
    for k in ("root_pos", "root_quat", "joint_pos"):
        out[k] = clip[k][start:end]
    return out


def resample(clip, fps_out=50.0):
    """Return root_pos, root_quat (wxyz), joint_pos on a fps_out grid, as mjlab's csv_to_npz does.

    The grid runs from 0 to the clip's last frame time inclusive when it lands on
    the grid; positions are lerped and orientations slerped between the two
    neighbouring input frames.
    """
    n_in = len(clip["root_pos"])
    duration = (n_in - 1) / clip["fps"]
    dt = 1.0 / fps_out
    n = int(np.floor(duration / dt + 1e-6)) + 1
    times = np.arange(n) * dt
    phase = times / duration if duration > 0 else np.zeros(n)
    i0 = np.floor(phase * (n_in - 1)).astype(int)
    i0 = np.clip(i0, 0, n_in - 1)
    i1 = np.minimum(i0 + 1, n_in - 1)
    blend = phase * (n_in - 1) - i0

    def lerp(x):
        """Return x (T_in, D) linearly interpolated at the grid."""
        return x[i0] * (1.0 - blend[:, None]) + x[i1] * blend[:, None]

    return lerp(clip["root_pos"]), slerp(clip["root_quat"][i0], clip["root_quat"][i1], blend), lerp(clip["joint_pos"])


def angular_velocity_world(quat_wxyz, dt):
    """Return the world-frame angular velocity (T, 3), rad/s, as mjlab's _so3_derivative does.

    Central difference q[t+1] * conj(q[t-1]) as a rotation vector over 2 dt, with
    the first and last values repeated at the ends.
    """
    if len(quat_wxyz) < 3:
        return np.zeros((len(quat_wxyz), 3))
    r = Rotation.from_quat(wxyz_to_xyzw(quat_wxyz))
    omega = (r[2:] * r[:-2].inv()).as_rotvec() / (2.0 * dt)
    return np.concatenate([omega[:1], omega, omega[-1:]], axis=0)


def centered_mean(track, window):
    """Return the centered mean of track (T, D) over `window` frames, indices clamped at the ends."""
    if window <= 1:
        return track
    half = window // 2
    offsets = np.arange(window) - half
    idx = np.clip(np.arange(len(track))[:, None] + offsets, 0, len(track) - 1)
    return track[idx].mean(axis=1)


def velocity_commands(root_pos, root_quat, fps, window=25):
    """Return body-frame [vx, vy, wz] (T, 3) as SuperMimic's velocity task derives its command.

    Root linear velocity by central differences (numpy.gradient, as torch.gradient)
    and world angular velocity by the SO(3) central difference, each averaged over
    a centered `window` of frames, then rotated into the frame of that frame's root
    orientation. Pass a clip resampled to 50 Hz to match training.
    """
    dt = 1.0 / fps
    v_w = np.gradient(root_pos, dt, axis=0) if len(root_pos) > 1 else np.zeros_like(root_pos)
    w_w = angular_velocity_world(root_quat, dt)
    inv = Rotation.from_quat(wxyz_to_xyzw(root_quat)).inv()
    v_b = inv.apply(centered_mean(v_w, window))
    w_b = inv.apply(centered_mean(w_w, window))
    return np.stack([v_b[:, 0], v_b[:, 1], w_b[:, 2]], axis=-1)


def urdf_velocity_limits(names, urdf=None):
    """Return the velocity limits (N,) rad/s of the named joints from a URDF's <limit velocity=...>.

    Raises FileNotFoundError when the URDF is missing and ValueError when a joint has
    no velocity limit: without them the joint-velocity rule would pass everything.
    """
    urdf = pathlib.Path(urdf or URDF)
    if not urdf.exists():
        raise FileNotFoundError(
            f"{urdf} is missing: it holds the H1-2 joint velocity limits. Initialise the "
            f"CL_Assets submodule (an SSH URL: needs a GitHub SSH key with access to "
            f"correlllab/CL_Assets):\n  git -C {REPO_ROOT} submodule update --init third_party/CL_Assets"
        )
    limits = {}
    for joint in ET.parse(urdf).getroot().iter("joint"):
        lim = joint.find("limit")
        if lim is not None and lim.get("velocity") is not None:
            limits[joint.get("name")] = float(lim.get("velocity"))
    missing = [n for n in names if not limits.get(n, 0.0) > 0.0]
    if missing:
        raise ValueError(f"{urdf}: no positive velocity limit for {', '.join(missing)}")
    return np.array([limits[n] for n in names])


def load_model(xml=MODEL_XML):
    """Return GMR's H1-2 MjModel with the shoulder-roll ranges set to the URDF's (see the module docstring)."""
    spec = mujoco.MjSpec.from_file(str(xml))
    for name, rng in gmr_patch.SHOULDER_ROLL_RANGES.items():
        spec.joint(name).range = rng
    return spec.compile()


def _geom_points(model, g):
    """Return points (K, 3) in the geom's body frame bounding geom g, or None for planes."""
    t = model.geom_type[g]
    s = model.geom_size[g]
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        m = model.geom_dataid[g]
        v = model.mesh_vert[model.mesh_vertadr[m] : model.mesh_vertadr[m] + model.mesh_vertnum[m]]
        v = v[ConvexHull(v).vertices] if len(v) >= 4 else v
    elif t == mujoco.mjtGeom.mjGEOM_BOX:
        v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s
    elif t in (
        mujoco.mjtGeom.mjGEOM_SPHERE,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        mujoco.mjtGeom.mjGEOM_CYLINDER,
        mujoco.mjtGeom.mjGEOM_ELLIPSOID,
    ):
        # A box around the shape: conservative (low) for the lowest-point checks.
        half = {
            mujoco.mjtGeom.mjGEOM_SPHERE: (s[0], s[0], s[0]),
            mujoco.mjtGeom.mjGEOM_CAPSULE: (s[0], s[0], s[1] + s[0]),
            mujoco.mjtGeom.mjGEOM_CYLINDER: (s[0], s[0], s[1]),
            mujoco.mjtGeom.mjGEOM_ELLIPSOID: tuple(s),
        }[t]
        v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
    else:
        return None
    rot = Rotation.from_quat(wxyz_to_xyzw(model.geom_quat[g]))
    return rot.apply(v) + model.geom_pos[g]


class H12:
    """The H1-2 model with joint tables and per-body hull points for ground checks."""

    def __init__(self, xml=None, urdf=None):
        """Load the model at `xml` (default MODEL_XML) and the velocity limits from `urdf` (default URDF).

        The defaults are read at call time; the shoulder-roll ranges are set in memory (load_model).
        """
        self.model = load_model(xml or MODEL_XML)
        self.data = mujoco.MjData(self.model)
        m = self.model
        hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        self.joint_names = [m.joint(j).name for j in hinges]
        self.qadr = np.array([m.jnt_qposadr[j] for j in hinges])
        self.lower = np.array([m.jnt_range[j][0] for j in hinges])
        self.upper = np.array([m.jnt_range[j][1] for j in hinges])
        self.vel_limit = urdf_velocity_limits(self.joint_names, urdf)
        self.golem_lower, self.golem_upper = golem_h12.target_range(self.joint_names)
        self.golem_vel_estop = golem_h12.estop_velocity(self.joint_names)
        free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self.root_adr = m.jnt_qposadr[free[0]]
        self.body_names = [m.body(b).name for b in range(m.nbody)]
        # One hull point set per body (world body excluded), from every geom of
        # the body, visual meshes included, deduplicated by mesh.
        self.body_points = {}
        for b in range(1, m.nbody):
            seen, pts = set(), []
            for g in range(m.ngeom):
                if m.geom_bodyid[g] != b:
                    continue
                key = ("mesh", m.geom_dataid[g]) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else ("geom", g)
                if key in seen:
                    continue
                seen.add(key)
                p = _geom_points(m, g)
                if p is not None:
                    pts.append(p)
            if pts:
                p = np.concatenate(pts)
                self.body_points[b] = p[ConvexHull(p).vertices] if len(p) >= 4 else p
        self.foot_ids = [self.body_names.index(n) for n in FOOT_BODIES]
        self.tool_ids = [self.body_names.index(n) for n in TOOL_BODIES]
        self.pelvis_id = self.body_names.index("pelvis")
        self.ankle_ids = {self.body_names.index(n) for n in ANKLE_BODIES}
        # Points that count for a non-foot floor contact: every non-ankle body's
        # hull, the shins cut to their knee end.
        self.contact_points = {}
        for b, p in self.body_points.items():
            if b in self.ankle_ids:
                continue
            if self.body_names[b] in KNEE_BODIES:
                p = p[p[:, 2] > KNEE_REGION_Z]
            self.contact_points[b] = p

    def joint_index(self, names):
        """Return the model joint index of each name, raising KeyError for an unknown one."""
        lookup = {n: i for i, n in enumerate(self.joint_names)}
        return np.array([lookup[n] for n in names])

    def to_model_order(self, clip):
        """Return the clip's joint_pos (T, 27) in the model's joint order, mapped by name."""
        out = np.zeros((len(clip["joint_pos"]), len(self.joint_names)))
        out[:, self.joint_index(clip["joint_names"])] = clip["joint_pos"]
        return out

    def fk(self, root_pos, root_quat, joint_pos):
        """Return body positions (T, nbody, 3) and rotation matrices (T, nbody, 3, 3), world.

        joint_pos is in the model's joint order; root_quat is wxyz.
        """
        m, d = self.model, self.data
        n = len(root_pos)
        xpos = np.empty((n, m.nbody, 3))
        xmat = np.empty((n, m.nbody, 3, 3))
        qpos = m.qpos0.copy()
        for t in range(n):
            qpos[self.root_adr : self.root_adr + 3] = root_pos[t]
            qpos[self.root_adr + 3 : self.root_adr + 7] = root_quat[t]
            qpos[self.qadr] = joint_pos[t]
            d.qpos[:] = qpos
            mujoco.mj_kinematics(m, d)
            xpos[t] = d.xpos
            xmat[t] = d.xmat.reshape(-1, 3, 3)
        return xpos, xmat

    def tool_positions_pelvis(self, xpos, xmat):
        """Return the left and right tool-frame positions (T, 2, 3), m, in the pelvis frame, from fk's output."""
        tools = xpos[:, self.tool_ids] + xmat[:, self.tool_ids] @ TOOL_OFFSET
        rel = tools - xpos[:, self.pelvis_id, None]
        return np.einsum("tji,tkj->tki", xmat[:, self.pelvis_id], rel)

    @staticmethod
    def lowest_points(xpos, xmat, points):
        """Return the per-frame lowest z (T, nbody) of each body's points, m; inf for bodies without."""
        low = np.full(xpos.shape[:2], np.inf)
        for b, p in points.items():
            if len(p):
                low[:, b] = (xmat[:, b, 2, :] @ p.T).min(axis=1) + xpos[:, b, 2]
        return low

    def clip_lowest(self, clip):
        """Return (lowest foot point (T,), lowest non-foot contact point (T,), lowest per body (T, nbody)).

        The non-foot points are `contact_points` (no ankle links, shins cut to the
        knee); the per-body array uses whole hulls. All z in m, world.
        """
        xpos, xmat = self.fk(clip["root_pos"], clip["root_quat"], self.to_model_order(clip))
        low = self.lowest_points(xpos, xmat, self.body_points)
        foot = low[:, self.foot_ids].min(axis=1)
        nonfoot = self.lowest_points(xpos, xmat, self.contact_points).min(axis=1)
        return foot, nonfoot, low
