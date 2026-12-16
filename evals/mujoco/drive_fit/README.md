# Hip-roll drive fits

These scripts fit `evals/mujoco/drive.py`'s series-elastic hip-roll drive (rotor J, gear spring k, damper c, plus the
delays) on the measured MuJoCo plant. The plant (`plant.py`) is GolemSysID's joint-dynamics table, applied by CL_Assets
c47975e's rule, with the hip rolls at armature 0.01, damping 0 and friction 0.2. The fits land in `../drive20.json`.

## `walking_fit.py`: the robot walking (the 2026-11-27 and 2026-12-15 fits)

Two curves come from the bags, `robot_curves.json`:
- the hip roll's command → reported angle;
- the policy's target → reported velocity, both sides.

The fit runs FastEnv60k on the bag's Nav2 schedule in the 2026-12-14 eval sim, with a multisine on both hip-roll
targets, and fits both curves at 10–30 Hz, weighting 16–24 Hz ×4.

It needs that sim's code (`git archive drive20`), FastEnv60k's export (from GOLEM history) and the bags' analysis
folder; the docstring lists the environment variables. `delay_ms` delays the joint targets, and `obs_delay_ms` delays
every joint's q and dq reading (all 27 joints, not the IMU).

## `hung_fit.py`: the hung robot's chirp and step (2026-12-16 SysID plan, item 4)

Run it on golem_sys_id `joint_excite` bags after `analysis/extract.py`. The sim replays each bag's own /lowcmd with
the robot hung by its pelvis (welded to the world; contacts off): the excited hip roll goes through the drive, and the other joints are passive (motors
off). The sim's encoder angle is then compared with the bag's:
- chirp: q / q_cmd in 2 Hz bins (log error, 16–24 Hz weighted ×4);
- step: rms error over the step amplitude.

Only the total latency shows on the hung robot. `--walking <grid json>` joins a walking grid at the same J, k, c and
delay and ranks the parameter sets by the sum of both errors.

```bash
# self-check: a synthetic bag, then the fit should find its parameters again
python -m evals.mujoco.drive_fit.hung_fit synth --mode chirp --out /tmp/x_chirp.npz --J 0.08 --k 2000 --c 10 --delay 6
python -m evals.mujoco.drive_fit.hung_fit grid --bags <npz>/0216_excite_left_hip_roll_chirp.npz \
    <npz>/0216_excite_left_hip_roll_step.npz <npz>/0216_excite_right_hip_roll_chirp.npz \
    <npz>/0216_excite_right_hip_roll_step.npz --walking grid_robocasa_d26.json --obs_delay 6 --jobs 2
```

Pass `--mjcf <CL_Assets>/mujoco_assets/h1_2_magpie.xml` for an MJCF that already carries the table (c47975e or later);
only the hip-roll line is then applied. `--hang band` hangs the robot from GOLEM's RoboCasa elastic band
(1e4 N/m, 2e3 N s/m, a rope hooked 0.55 m above torso_link) instead of welding the pelvis: for GOLEM sim dry runs; on
GOLEM's 2026-12-16 dry run the true parameters score 0.008 with it, 0.062 welded. `--hip_roll_damping` makes the hip
rolls' link damping a grid axis. A chirp up to 25 Hz cannot tell a heavier rotor from a longer delay; the steps'
onsets can (the rotor starts at kp step / J after the delay): `--onset_weight 1` adds their error (the first 30 ms
after each edge) to the ranking. On the dry run it puts the truth (J 0.08, 4 ms) first, 0.015 against J 0.05 at 6 ms
0.017. For the real bags: `--hang weld --onset_weight 1`, the delay cross-checked against excite.py's delay fit. `--plant mjcf` keeps the MJCF's own joints (GOLEM's sim before
c47975e: link damping 10), for comparing with a GOLEM sim dry run. Beside a training: at most 2 workers, nice 19, on the E-cores:
`taskset -c 16-23 nice -n 19 ... --jobs 2`.
