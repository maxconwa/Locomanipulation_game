# AMASS -> H1-2 kinematic clips

Turns an unpacked AMASS directory into filtered, selected H1-2 clips for SuperMimic
(the clip format is in `docs/supermimic/plan.md`). Work package 2 of that plan.

## Licence of the data

AMASS and the SMPL-X body models are licensed for non-commercial research only, to the
person who registered. Everything derived from them — the GMR pkls, the clips, the
mjlab motions, the reports that list clip names, and the policies trained on them — is
under the same terms: **do not commit or redistribute it**. That is why all of it goes
to `data/` at the repository root, which `.gitignore` excludes. The tests use
procedurally generated motions only (`tests/standins.py`); no mocap file is in the repository.

## Setup (fresh clone)

```bash
git lfs install
git submodule update --init --recursive     # third_party/CL_Assets is an SSH URL (git@github.com:correlllab/...):
                                            # it needs a GitHub SSH key with access to it
python3 tools/amass/gmr_patch.py apply      # GMR's H1-2 gets the URDF shoulder-roll limits (idempotent)
```

`uv` creates GMR's environment (`third_party/GMR`) on the first `uv run`; every stage
runs in it. `python3 tools/amass/gmr_patch.py` with no argument only checks the patch.

## What to download

Both need your own registration and accept a non-commercial licence.

1. **SMPL-X body models**: "SMPL-X v1.1" (`models_smplx_v1_1.zip`) from
   https://smpl-x.is.tue.mpg.de. Copy `models/smplx/SMPLX_NEUTRAL.npz`,
   `SMPLX_FEMALE.npz` and `SMPLX_MALE.npz` into `third_party/GMR/assets/body_models/smplx/`
   (or anywhere, with `AMASS_BODY_MODELS` set to the directory that holds `smplx/`).
   GMR's `smplx` package opens the `.npz` files (its default `ext`); AMASS SMPL-X N
   motions are gender `neutral`, so `SMPLX_NEUTRAL.npz` is the one that must be there.
2. **AMASS**, https://amass.is.tue.mpg.de, the **SMPL-X N** column (not SMPL+H, not
   SMPL-X G). One archive per dataset; unpack them all into one directory:
   `for f in *.tar.bz2; do tar -xjf "$f"; done` in `~/Downloads/amass` gives
   `~/Downloads/amass/CMU/...`, `~/Downloads/amass/KIT/...`. The retarget stage refuses a
   directory with no motions, with only archives, or with SMPL+H files (keys `poses`,
   `mocap_framerate` instead of `pose_body`, `root_orient`, `trans`, `betas`, `gender`,
   `mocap_frame_rate`), and says which download is needed.

Recommended order for locomotion (minutes are the AMASS paper's mocap durations,
quoted from memory; the archive sizes were not verified — the download page lists them):

| dataset | ~min | why |
|---|---|---|
| CMU | 543 | largest varied set: walks, runs, turns, sidesteps, backwards, start/stop (file names are numbers: tagged by the measured velocities) |
| KIT | 662 | many walks (slow/medium/fast, turns, backwards, sideways), descriptive names |
| BMLrub (BioMotionLab_NTroje) | 523 | walks and jogs of ~100 subjects; its treadmill clips are excluded by name (the root does not move) |
| ACCAD | 27 | walking, running and turning sets with descriptive names |
| HumanEva | 8 | walk, jog, small |
| Transitions | 15 | walk/run/stand transitions (start/stop) |
| BMLmovi | 161 | everyday actions incl. walking, jogging, sidestepping, reaching |
| MPI_HDM05 | 145 | locomotion sections (walk, sidestep, turn, hop) |

For the arms, standing manipulation and gesture sets add end-effector variety; the
selection keeps any clip whose arms move enough while the base is slow.

## The procedure: probe, look, then the full run

```bash
# 1. Probe: 20 motions spread evenly over the whole set, one worker, every stage.
AMASS_LIMIT=20 AMASS_WORKERS=1 tools/amass/run_amass.sh ~/Downloads/amass data/probe
#    The retarget stage ends with the s per motion, the peak RSS per worker, how many
#    workers fit in memory and the ETA of the rest by count and by file size.
#    Check that data/probe/amass_pkl/_failed.tsv does not exist, read the summary's
#    failure reasons and data/probe/reports/*.png, and look at a few clips:
uv run --project third_party/GMR --with matplotlib python tools/amass/render_clip.py \
    data/probe/clips/all/*/*/*.npz --out data/probe/videos

# 2. The full run, with the worker count the probe suggested (default 8), inside tmux
#    (or nohup): it takes hours, and a closed terminal's SIGHUP stops the retarget stage.
AMASS_WORKERS=8 tools/amass/run_amass.sh ~/Downloads/amass          # outputs under data/
```

Re-run the same command to resume after an interruption: every stage skips what is done.
`tools/amass/run_amass.sh --help` lists the environment knobs (`AMASS_WORKERS`,
`AMASS_LIMIT`, `AMASS_RETRY_FAILED`, `AMASS_MOTION_TIMEOUT`, `AMASS_MIN_FREE_GB`,
`AMASS_BODY_MODELS`, `AMASS_SKIP_HARD`, `CLIP_WORKERS`, `AMASS_KEEP_AT_LIMIT`,
`AMASS_MIRROR`, `AMASS_MAX_TIER`, `AMASS_STAGES`) and the exit codes:

| `run_amass.sh` exit | meaning |
|---|---|
| 0 | done; motions that failed to retarget are listed in `amass_pkl/_failed.tsv` and skipped |
| 1 | a stage failed, or the retarget stage aborted: later stages did not run; re-run to resume |
| 2 | bad arguments or input, SMPL-X body models missing, or GMR's patch not applied |

`retarget_amass.py`'s own exit codes: 0 all done; 1 completed with some motions failed
(the pipeline goes on); 2 bad input or patch missing; 3 aborted (SIGINT, SIGTERM or
SIGHUP, three worker deaths in a row, or a stuck pool). `run_amass.sh` stops on 2 and 3.

Failure handling in the retarget stage: each motion in progress has a marker in
`amass_pkl/_inflight/`. A motion that raises, takes longer than `AMASS_MOTION_TIMEOUT`
(default 1800 s; its worker is killed), or whose worker dies (the kernel's out-of-memory
killer) is written to `amass_pkl/_failed.tsv` with the reason, and the run goes on. If
the whole run is killed, its in-flight motions are recorded at the next start. Failed
motions are not retried unless `AMASS_RETRY_FAILED=1`; one that then succeeds leaves the list.

Rendering: `render_clip.py` uses MuJoCo's renderer with `MUJOCO_GL=egl` (the GPU on an
NVIDIA machine) or `MUJOCO_GL=osmesa` (CPU, needs libOSMesa); without an OpenGL context it
draws stick figures with matplotlib on the CPU (`--backend sticks` forces that).

## Stages (all in GMR's uv environment, CPU only)

1. `retarget_amass.py` — GMR's per-motion retarget (same steps and pkl keys as
   `third_party/GMR/scripts/smplx_to_robot_dataset.py`) with these differences: FK on the CPU (the
   script hard-codes `cuda:0`); the SMPL-X forward pass in 1000-frame chunks without autograd or
   vertices; workers started 10 s apart, each waiting for 4 GB free before a motion (the script
   waits for 30 GB, which a 31 GB machine never has); one thread per worker and GMR's prints
   silenced; BMLrub and EKUT not dropped by name; atomic writes; the failure handling above.
2. `pkl_to_clip.py` — pkl -> clip: `root_rot` xyzw -> `root_quat` wxyz (sign-continuous),
   the model's 27 joint names, fps kept. **Re-grounds the feet**: GMR puts the lowest
   body *origin* at z = 0, leaving the soles 0.045 m under the floor; the clip is shifted
   so the median over frames of the lowest foot point is 0.
3. `filter_clips.py` — MuJoCo FK per clip; metrics, `passed`, `reason` and the kept
   segment in `reports/filter_report.csv`.
4. `select_clips.py` — legs tiers and the arms tag, trimmed (and mirrored) copies in
   `clips/selected/`, `reports/manifest.csv`, velocity coverage (`coverage.png`,
   `coverage_bins.csv`, `coverage_regions.csv`) and end-effector coverage
   (`ee_coverage.png`, `ee_coverage_bins.csv`).
5. `summary.py` — motions retargeted and failed (by kind), clips in, passed (failures by
   reason, `at_limit` failures by joint), selected per tier, hours.

Then, per the plan: `cd h12_train && uv run python -m h12_train.scripts.clip_to_motion ../data/clips/selected ../data/motions`.

## Outputs (`data/` at the repository root)

| path | content |
|---|---|
| `amass_pkl/` | GMR pkls, AMASS tree mirrored; `_failed.tsv`, `_inflight/` |
| `clips/all/` | every motion as a clip |
| `clips/selected/` | the training set: passing segments selected for the legs or the arms, plus `*_mirror.npz` |
| `reports/filter_report.csv` | one row per clip: metrics, `passed`, `reason`, `seg_start`/`seg_end`, worst joints |
| `reports/manifest.csv` | selected clips, tier 0 (locomotion) first: duration, tier, `arms`, tags, mean command, arm metrics |
| `reports/coverage*.{png,csv}` | seconds of body-frame `[vx, vy, wz]` per bin and per named region; `thin` flags |
| `reports/ee_coverage*.{png,csv}` | seconds of each Magpie tool frame per 10-cm cell of the pelvis frame |

Durations everywhere are (frames - 1) / fps, the time from the first frame to the last,
as `h12_train`'s `Clip.duration`.

## Model and limits

GMR's `unitree_h1_2` is `third_party/GMR/assets/unitree_h1_2/h1_2_handless.xml`: the same 27 joints
in the same order, axes, body offsets and zero pose as
`third_party/CL_Assets/mujoco_assets/h1_2_handless.xml`, so no joint mapping is needed. The
shoulder roll is narrowed inward to **0.19 rad, the H1-2 URDF's limit**
(`CL_Assets/ros_assets/h1_2_handless.urdf`); GMR's MJCF, CL_Assets' MJCF and golem_safety's joint
table allow 0.38. At 0.19 the upper arm already touches the torso's collision shape, so the
narrower range keeps the retargeted arms off the torso. GMR's IK clamps at its MJCF ranges, so
the retarget stage needs `patches/gmr_h1_2_shoulder_roll_urdf_limit.patch` in GMR's working tree
(`gmr_patch.py` checks it before retargeting and prints the `git -C ... apply` command); the
later stages set the same ranges on the model in memory (`h12kin.load_model`) and do not need
it. Its leg/torso collision geoms are simplified; the filter uses every body's mesh hull,
which both files share.

Two more limit sets come in: joint velocity limits from the URDF (a missing URDF, or a joint
without a limit, is an error), and golem_safety's H1-2 joint table under `relax_safety_split`
(`golem_h12.py`, checked against `~/GOLEM` by the tests when it is there; `GOLEM_DIR` moves it):
position targets clipped to the table range shrunk by 1 mm, and the estop at |dq| above
table velocity x ratio — shoulders 9, elbows and shoulder yaw 20, knees 14, hips and torso 23,
ankles 27, wrists 31.4 rad/s. Selected clips have every joint clamped into the model range
intersected with that target range.

## Filter thresholds (`THRESHOLDS` in `filter_clips.py`)

A frame rule marks frames bad; bad frames grow by `dilate_s`; the clean segments are tried
longest first and the first that passes the clip rules is kept. GUESS = not calibrated yet:
check them against `reports/filter_report.csv` after the probe.

| key | default | rule |
|---|---|---|
| `pelvis_z_min` / `_max` | 0.70 / 1.30 m (max GUESS) | sitting, squatting, kneeling / jumping |
| `tilt_max_deg` | 35 | pelvis z from vertical: lying, bending to the floor |
| `penetration_m` | -0.08 m (was -0.05; probe: clean walks dip to -9 cm) | lowest foot point |
| `nonfoot_clearance_m` | 0.04 m | any non-ankle body (shins: knee end) on the floor |
| `airborne_m`, `max_flight_s`, `max_airborne_frac` | 0.03 m, 0.35 s, 0.5 (GUESS) | jumps (running flight is ~0.1-0.15 s); also a 10-cm platform step, whose raised half is airborne after re-grounding |
| `limit_violation_rad` | 0.02 | joint beyond the model range |
| `limit_margin_rad`, `max_at_limit_frac` | 1 deg, 0.5 (GUESS) | clip rule: the share of the segment the worst joint spends within the margin of the model range or of golem_safety's target range. GMR's IK clamps at the model range, so some saturation is normal; this rejects clips that sit on a limit. `AMASS_KEEP_AT_LIMIT=1` (`--keep-at-limit`) only reports it |
| `joint_vel_ratio` | 1.0 | \|dq/dt\| over the URDF velocity limit |
| `golem_vel_ratio` | 0.9 | \|dq/dt\| over golem_safety's estop velocity: a reference the robot cannot track without an estop. Stricter than the URDF rule on every joint but the ankles (estop 27 vs URDF 9 rad/s) |
| `root_speed_max`, `root_acc_max`, `root_angvel_max` | 5 m/s, 50 m/s², 12 rad/s (GUESS) | retarget glitches |
| `support_window_s`, `support_drift_m` | 1 s, 0.07 m | stairs, ramps, platforms |
| `min_duration_s`, `dilate_s` | 2 s, 0.25 s (GUESS) | |

The report names the worst joint of the at-limit, URDF-velocity and golem-velocity measures
(blank when the measure is 0). There is no rule on `support_range` (the windowed foot
minimum's max - min, reported): on the synthetic 10-cm platform step the flight rule already
fails the clip, and a step low enough to stay under the airborne threshold (under ~6 cm)
has a range no larger than what a retargeted flat walk may show; add one if the real
reports show a value that separates them.

## Selection (`select_clips.py`)

Two taggings per passing clip; a clip is selected when either wants it (both agents train
on the same clips, whole-body):

- **legs**: the velocity command SuperMimic's task derives (50 Hz, 25-frame centered mean,
  the window clamped to the clip's own first and last frames, root frame) gives tags held
  for 1 s (`SUSTAIN_S`, GUESS) and a tier: 0 locomotion, 1 standing, 2 other. Selected up
  to `AMASS_MAX_TIER` (default 1).
- **arms**: the Magpie tool frames (0.232 m along each `wrist_yaw_link` x, h12_train's
  `<side>_grasp_frame` site) in the pelvis frame while the base is slow (|v| < 0.3 m/s,
  |wz| < 0.5 rad/s): `arms` = 1 when one hand visits at least 6 cells of 10 cm with a
  90th-percentile speed of at least 0.25 m/s, over at least 1 s of slow base (all GUESS).
  Selected at any tier.

Names never select or tier a clip; only truly unsuitable activities are excluded, by
whole word (`NAME_EXCLUDE`: sit, chair, lie, lying, crawl, kneel, climb, stairs, ladder,
treadmill, handstand, cartwheel, flip, somersault, fall, ski, skate, bicycle, horse, ...);
the filter rejects most of these by their kinematics anyway. Manipulation, sports and
dance names (pick, lift, throw, ball, box, punch, kick, dance) are kept. Coverage bins are
`thin` under 5 s (`--min-bin-seconds`), regions under 2 % of the set (GUESS).

## Tests

```bash
uv run --project third_party/GMR --with matplotlib pytest tools/amass/tests   # from the repository root
```

They run on procedurally generated stand-ins in GMR's exact pkl format (`tests/standins.py`:
a parametric gait on a moving root with the lowest foot point on the floor every frame, a
stand, an arm reach, and clips built to break each rule; `python tools/amass/tests/standins.py
<dir>` writes the set for a manual run with `AMASS_STAGES=convert,filter,select`), and on
`tests/fake_retarget.py`, which stands in for GMR to test the worker pool's handling of
failing, hung and killed motions. `test_models.py` fails with the `git apply` command when
GMR's working tree lacks the patch. The GMR retarget itself is untested until the body
models and AMASS are here.
