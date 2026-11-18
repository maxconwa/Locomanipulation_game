"""Render kinematic clips to mp4 on the H1-2 model, with a camera following the pelvis, to eyeball retargets.

Usage (from the repository root):
  uv run --project third_party/GMR --with matplotlib python tools/amass/render_clip.py <clip.npz> [...]
      [--out DIR] [--backend auto|mujoco|sticks] [--width W] [--height H] [--seconds S]

Each clip becomes <out>/<clip name>.mp4 (default out: next to the clip) at the clip's
frame rate. Backends:
  mujoco  MuJoCo's renderer on GMR's H1-2 meshes (the model h12kin loads). It needs an
          OpenGL backend: MUJOCO_GL=egl (the default here; on an NVIDIA machine it uses
          the GPU) or MUJOCO_GL=osmesa (CPU; needs libOSMesa installed).
  sticks  the bodies as a stick figure (each body joined to its parent) and the tool
          frames as dots, drawn by matplotlib on the CPU, with no OpenGL at all.
  auto    (default) mujoco, or sticks when no OpenGL context can be made.
"""

import argparse
import os
import pathlib
import sys

os.environ.setdefault("MUJOCO_GL", "egl")  # before mujoco is imported (by h12kin)

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import h12kin

CAMERA = dict(distance=3.0, azimuth=135.0, elevation=-15.0)  # m, deg, deg; follows the pelvis


def clip_qpos(clip, h12):
    """Return the model's qpos (T, nq) for every frame of a clip."""
    q = np.tile(h12.model.qpos0, (len(clip["root_pos"]), 1))
    q[:, h12.root_adr : h12.root_adr + 3] = clip["root_pos"]
    q[:, h12.root_adr + 3 : h12.root_adr + 7] = clip["root_quat"]
    q[:, h12.qadr] = h12.to_model_order(clip)
    return q


def frames_mujoco(clip, h12, width, height):
    """Yield RGB frames (H, W, 3) of a clip rendered by MuJoCo, the camera tracking the pelvis."""
    import mujoco

    m = h12.model
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, width)
    m.vis.global_.offheight = max(m.vis.global_.offheight, height)
    renderer = mujoco.Renderer(m, height, width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = h12.pelvis_id
    cam.distance, cam.azimuth, cam.elevation = CAMERA["distance"], CAMERA["azimuth"], CAMERA["elevation"]
    d = mujoco.MjData(m)
    try:
        for q in clip_qpos(clip, h12):
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            renderer.update_scene(d, camera=cam)
            yield renderer.render().copy()
    finally:
        renderer.close()


def frames_sticks(clip, h12, width, height):
    """Yield RGB frames (H, W, 3) of a clip drawn as a stick figure by matplotlib, centered on the pelvis."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xpos, xmat = h12.fk(clip["root_pos"], clip["root_quat"], h12.to_model_order(clip))
    tools = xpos[:, h12.tool_ids] + xmat[:, h12.tool_ids] @ h12kin.TOOL_OFFSET
    parent = h12.model.body_parentid
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100, facecolor="white")
    ax = fig.add_subplot(projection="3d")
    for t in range(len(xpos)):
        ax.cla()
        cx, cy = xpos[t, h12.pelvis_id, :2]
        for b in range(2, h12.model.nbody):
            seg = xpos[t, [parent[b], b]]
            ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], color="#2a6fb0", linewidth=2)
        ax.scatter(tools[t, :, 0], tools[t, :, 1], tools[t, :, 2], color="#d1495b", s=20)
        gx, gy = np.meshgrid(
            np.arange(np.floor(cx) - 1, np.floor(cx) + 3), np.arange(np.floor(cy) - 1, np.floor(cy) + 3)
        )
        ax.plot_wireframe(gx, gy, np.zeros_like(gx), color="#bbbbbb", linewidth=0.5)
        ax.set_xlim(cx - 1, cx + 1)
        ax.set_ylim(cy - 1, cy + 1)
        ax.set_zlim(0, 2)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=-CAMERA["elevation"], azim=CAMERA["azimuth"] + 180.0)
        ax.set_title(f"t = {t / clip['fps']:.2f} s", fontsize=9)
        fig.canvas.draw()
        yield np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)


def mujoco_available(h12):
    """Return '' when MuJoCo can make an OpenGL context here, else why not."""
    import mujoco

    try:
        mujoco.Renderer(h12.model, 64, 64).close()
        return ""
    except Exception as e:
        return f"{type(e).__name__}: {e}".splitlines()[0]


def render(path, out_dir, h12, backend, width, height, seconds):
    """Render one clip to <out_dir>/<name>.mp4 with the given backend; return the output path."""
    import imageio

    clip = h12kin.load_clip(path)
    if seconds:
        clip = h12kin.slice_clip(clip, 0, int(round(seconds * clip["fps"])) + 1)
    out = pathlib.Path(out_dir or pathlib.Path(path).parent) / (pathlib.Path(path).stem + ".mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    frames = frames_mujoco if backend == "mujoco" else frames_sticks
    with imageio.get_writer(out, fps=clip["fps"], codec="libx264", macro_block_size=1) as w:
        for img in frames(clip, h12, width, height):
            w.append_data(img)
    return out


def main(argv=None):
    """Render every clip given; return 2 when the mujoco backend was asked for and has no OpenGL."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--out", help="output directory (default: next to each clip)")
    ap.add_argument("--backend", choices=("auto", "mujoco", "sticks"), default="auto")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--seconds", type=float, default=0.0, help="render only the first S seconds (0 = all)")
    a = ap.parse_args(argv)
    h12 = h12kin.H12()
    backend = a.backend
    if backend != "sticks":
        why = mujoco_available(h12)
        if why and backend == "mujoco":
            print(
                f"render_clip: MuJoCo cannot render here (MUJOCO_GL={os.environ['MUJOCO_GL']}): {why}", file=sys.stderr
            )
            return 2
        if why:
            print(f"render_clip: no OpenGL ({why}); drawing stick figures instead", file=sys.stderr)
            backend = "sticks"
        else:
            backend = "mujoco"
    for p in a.clips:
        print(f"render_clip: {render(p, a.out, h12, backend, a.width, a.height, a.seconds)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
