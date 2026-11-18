"""Check or apply the shoulder-roll patch in GMR's working tree (the retarget stage needs it).

Usage:
  python3 tools/amass/gmr_patch.py [check|apply]

GMR's IK clamps every joint at its MJCF range, so GMR retargets to the H1-2 URDF's
shoulder-roll range (0.19 rad inward, `patches/gmr_h1_2_shoulder_roll_urdf_limit.patch`)
only when that patch is applied to `third_party/GMR`. `check` (the default) exits 0 when
it is and 2 with the command that applies it when it is not; `apply` applies it unless it
already is (idempotent) and exits 2 when it applies neither forward nor in reverse. The
later stages do not need the patch: `h12kin` sets the same ranges on the model in memory.
Standard library only, so it runs with any python3.
"""

import pathlib
import subprocess
import sys
import xml.etree.ElementTree as ET

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
GMR_ROOT = REPO_ROOT / "third_party" / "GMR"
GMR_XML_REL = pathlib.Path("assets") / "unitree_h1_2" / "h1_2_handless.xml"
PATCH = REPO_ROOT / "patches" / "gmr_h1_2_shoulder_roll_urdf_limit.patch"
# rad: the H1-2 URDF's shoulder-roll ranges (CL_Assets ros_assets/h1_2_handless.urdf);
# GMR's MJCF has +-0.38 inward, golem_safety's joint table too.
SHOULDER_ROLL_RANGES = {
    "left_shoulder_roll_joint": (-0.19, 3.4),
    "right_shoulder_roll_joint": (-3.4, 0.19),
}


def apply_command(gmr_root=GMR_ROOT):
    """Return the shell command that applies the patch to GMR's working tree."""
    return f"git -C {gmr_root} apply {PATCH}"


def problem(gmr_root=GMR_ROOT):
    """Return '' when GMR's H1-2 MJCF has the URDF shoulder-roll ranges, else what is wrong and the fix."""
    xml = pathlib.Path(gmr_root) / GMR_XML_REL
    if not xml.exists():
        return (
            f"{xml} does not exist: initialise the submodule with\n"
            f"  git -C {REPO_ROOT} submodule update --init third_party/GMR"
        )
    joints = {j.get("name"): j.get("range") for j in ET.parse(xml).getroot().iter("joint")}
    wrong = []
    for name, (lo, hi) in SHOULDER_ROLL_RANGES.items():
        found = joints.get(name)
        values = [float(v) for v in found.split()] if found else None
        if values != [lo, hi]:
            wrong.append(f"{name} range {found!r}, expected '{lo:g} {hi:g}'")
    if not wrong:
        return ""
    return (
        f"GMR's H1-2 model ({xml}) does not have the URDF shoulder-roll limits: "
        + "; ".join(wrong)
        + f".\nApply the patch:\n  {apply_command(gmr_root)}\n"
        f"(or: python3 {pathlib.Path(__file__).resolve()} apply)"
    )


def require(gmr_root=GMR_ROOT):
    """Raise RuntimeError with the fix when the patch is not in GMR's working tree."""
    msg = problem(gmr_root)
    if msg:
        raise RuntimeError(msg)


def apply(gmr_root=GMR_ROOT):
    """Apply the patch unless it already is; return '' on success, else the error."""
    if not problem(gmr_root):
        return ""

    def git_apply(*extra):
        """Return the completed `git apply` of the patch in GMR's tree with extra flags."""
        return subprocess.run(["git", "-C", str(gmr_root), "apply", *extra, str(PATCH)], capture_output=True, text=True)

    check = git_apply("--check")
    if check.returncode != 0:
        return (
            f"{PATCH} does not apply to {pathlib.Path(gmr_root) / GMR_XML_REL}:\n{check.stderr.strip()}\n"
            "GMR's pin or its working tree changed; edit the two shoulder-roll ranges by hand "
            f"to {SHOULDER_ROLL_RANGES}."
        )
    done = git_apply()
    if done.returncode != 0:
        return done.stderr.strip()
    return problem(gmr_root)


def main(argv=None):
    """Check (default) or apply the patch; exit 0 when it is in place, 2 when not."""
    argv = sys.argv[1:] if argv is None else argv
    action = argv[0] if argv else "check"
    if action not in ("check", "apply"):
        print(__doc__, file=sys.stderr)
        return 2
    msg = apply() if action == "apply" else problem()
    if msg:
        print(f"gmr_patch: {msg}", file=sys.stderr)
        return 2
    print(f"gmr_patch: GMR's H1-2 has the URDF shoulder-roll limits ({GMR_ROOT / GMR_XML_REL})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
