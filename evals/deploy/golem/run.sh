#!/usr/bin/env bash
# The deploy test in GOLEM: an export run by golem_control's whole_body_control_node (CONTROLLER) in GOLEM's RoboCasa sim, under the full
# bringup (lmg_sim.launch.py: the safety layer, FAST-LIO, ...), driven by THE command program
# (evals/deploy/golem/program.py) on /cmd_vel, then scored (evals/deploy/golem/score.py).
#
#   bash evals/deploy/golem/run.sh <export dir> <out dir>       (out new or empty)
#
# Uses ~/GOLEM as it is checked out ($GOLEM): its tests/sim/common.sh sets the containers up (the RoboCasa sim and a
# ros container in its network namespace, no network of their own, the core_ws build cached, a DDS domain that is
# never 0), and its test_lmg_explore.py records the sim (the pelvis, the whole qpos, contacts, model.mjb). Nothing in
# GOLEM is changed: the export is staged into <out>/policy (its yaml as h12.yaml) and bind-mounted over
# the controller's policy folder (controllers.py) in the ros container, and this repo's evals/ is mounted beside it for the
# driver (drive.py). GPU needed (the sim's cameras and lidar render with EGL); about 5 minutes.
#
# Env: GOLEM (default ~/GOLEM), ROS_DOMAIN_ID (default 196), SIM_IMAGE, ROS_IMAGE (GOLEM's defaults),
#   LMG_SIM_ARGS (golem_sim.py's scene, default "--task Blank --seed 42": the robot alone on an empty
#   floor; PART=planned: GOLEM's stack tests' kitchen),
#   GOLEM_SPAWN_BACKOFF (m, default unset; only for a GOLEM without fixed starts, golem_robocasa/spawns.yaml), ARM_GOALS (default 40), SKILL_GOALS (skill_goals.npz),
#   IMU_CALIBRATION_FILE: mounted over the controller's config/imu_calibration.yaml (default: GOLEM's own, as checked out),
#   PART: program (default: the above), or planned: planned arm moves through golem_skills and golem_ompl instead of the
#   program and the direct goals (planned.py, scored by planned_score.py),
#   CONTROLLER: golem_control (default) or lmg_deploy (marl_deploy_node, for a GOLEM whose lmg_sim starts it, such as
#   46a8ce6d): controllers.py; split: GOLEM's leg policy and arm IK, a comparison, not the gate's (its LEFT_OUT),
#   ROWS, ROWS_TIMES: some of PART=rows' rows, and how often (rows.py), SKILLS_ARGS: more ROS arguments for PART=planned's golem_skills node, as
#   "-p blend_planned_moves:=true",
#   SCORE_PYTHON: the python that draws the arm goals and scores (mujoco, torch, numpy, scipy, yaml; default python3).
# Exit: 0 when the drive and the scoring pass; 1 when a check fails or a step does; 2 bad arguments; 3 build failure.
set -eo pipefail
EXPORT=${1:?usage: run.sh <export dir> <out dir>}
OUT_ARG=${2:?usage: run.sh <export dir> <out dir>}
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
GOLEM=${GOLEM:-$HOME/GOLEM}
EXPORT=$(cd "$EXPORT" && pwd)
PART=${PART:-program}
case "$PART" in
    program) DRIVE=drive.py SCORE=score LAUNCH_ARGS= LAUNCH_ENV= ;;
    # the planner hears one cloud, planned.py's (planner_obstacles: a GOLEM from before #227), and its answers are kept
    planned) DRIVE=planned.py SCORE=planned_score LAUNCH_ARGS="obstacles:=/gate/obstacles=0.0 planner_obstacles:=/gate/obstacles=0.0"
             LAUNCH_ENV='GATE_PLANS=/out/plans.jsonl' ;;
    # rows of arm goals close together (GOLEM #244), not a part of the gate
    rows) DRIVE=rows.py SCORE=rows_score LAUNCH_ARGS= LAUNCH_ENV= ;;
    *) echo "[lmg_evals] PART is program, planned or rows, not '$PART'" >&2; exit 2 ;;
esac
LAUNCH_ENV="GATE_TICKS=/out/ticks.npy $LAUNCH_ENV PYTHONPATH=/home/code/lmg_evals/evals/deploy/golem/record_plans:\$PYTHONPATH"
CONTROLLER=${CONTROLLER:-golem_control}
case "$CONTROLLER" in
    lmg_deploy) POLICY=lmg_deploy/policies/h12 LAUNCH="golem_bringup lmg_sim.launch.py" ;;
    golem_control) POLICY=golem_control/policies/lmg_h12 LAUNCH=/home/code/lmg_evals/evals/deploy/golem/control_sim.launch.py ;;
    split) POLICY= LAUNCH="golem_bringup h12_sim.launch.py" LAUNCH_ARGS="use_vision:=false use_skills:=false $LAUNCH_ARGS" ;;
    *) echo "[lmg_evals] CONTROLLER is lmg_deploy, golem_control or split, not '$CONTROLLER'" >&2; exit 2 ;;
esac
# which controller this GOLEM's own lmg_sim starts: the launch file keeps its name when the node in it changes
GAME=$GOLEM/core_ws/src/golem_bringup/launch/h12/h12_locomanipulationgame.launch.py
STARTS=$(grep -oE "executable='(marl_deploy_node|whole_body_control_node)'" "$GAME" | cut -d"'" -f2 | sort -u | tr '\n' ' ' || true)
case "$CONTROLLER $STARTS" in
    "split "*) [ -f "$GOLEM/core_ws/src/golem_control/launch/lower_control.launch.py" ] || { echo "[lmg_evals] this GOLEM has no golem_control" >&2; exit 2; } ;;
    "lmg_deploy marl_deploy_node " | "golem_control marl_deploy_node ") ;;
    "golem_control whole_body_control_node ") LAUNCH="golem_bringup lmg_sim.launch.py" ;;   # nothing to replace
    *) echo "[lmg_evals] CONTROLLER=$CONTROLLER, but this GOLEM's lmg_sim starts: ${STARTS:-neither controller}" >&2; exit 2 ;;
esac
[ "$CONTROLLER" = split ] || [ -f "$GOLEM/core_ws/src/$POLICY/export.yaml" ] || { echo "[lmg_evals] this GOLEM has no $POLICY" >&2; exit 2; }
export CONTROLLER   # planned_score.py reads it
[ "$CONTROLLER" != split ] && grep -rqs "ARM GUARD: " "$GOLEM/core_ws/src/${POLICY%%/*}/${POLICY%%/*}" && ARM_GUARD=yes || ARM_GUARD=no   # controllers.guard_of
[ -f "$EXPORT/export.yaml" ] || { echo "[lmg_evals] $EXPORT has no export.yaml" >&2; exit 2; }
[ -f "$GOLEM/tests/sim/common.sh" ] || { echo "[lmg_evals] no GOLEM checkout at $GOLEM" >&2; exit 2; }
if [ -n "${GOLEM_SIM_ODOM:-}" ]; then
    echo "[lmg_evals] unset GOLEM_SIM_ODOM: the deploy runs on FAST-LIO's odometry" >&2
    exit 2
fi
export OUT=$OUT_ARG
SIM_ENV=(-e GOLEM_SIM_ODOM=0 -e GOLEM_LIDAR= -e "GOLEM_SPAWN_BACKOFF=${GOLEM_SPAWN_BACKOFF:-}")
source "$GOLEM/tests/sim/common.sh"
# The scene: GOLEM's Blank task, the robot alone on an empty floor (Max, 2026-12-19), not the stack tests' layout 9
# kitchen, where the program's moves walked the robot into the fixtures (score.py checks the room along its path and
# any contact). common.sh's sim_test_start_sim fixes the kitchen's arguments; its own copy here takes LMG_SIM_ARGS.
# The planned part stands still and runs for minutes: it keeps the kitchen. On the empty floor FAST-LIO has only the floor to go
# by and drifts away, kilometres in 5 min; the map grows with it, and the skills' process hears no heartbeat while it reads one.
[ "$PART" = planned ] && scene="--layout 9 --style 9 --seed 42" || scene="--task Blank --seed 42"
LMG_SIM_ARGS=${LMG_SIM_ARGS:-$scene}
start_sim_def=$(declare -f sim_test_start_sim)
kitchen='--layout [^ ]+ --style [0-9]+ --seed [0-9]+'   # the layout is a number, or a variable with a default
[[ $start_sim_def =~ $kitchen ]] || {
    echo "[lmg_evals] GOLEM's sim_test_start_sim no longer passes '--layout … --style … --seed …'; update run.sh" >&2
    exit 2
}
eval "${start_sim_def//"${BASH_REMATCH[0]}"/\$LMG_SIM_ARGS}"
sim_test_setup h12 sim lmg_evals lmg-evals program 196
sim_test_log_load

# the export, staged as policies/h12 (lmg_sim's launch reads policies/h12/h12.yaml)
mkdir -p "$OUT/policy"
cp -r "$EXPORT"/. "$OUT/policy/"
yaml=$(ls "$OUT"/policy/*.yaml | grep -v '/export.yaml$' | head -1)
[ -n "$yaml" ] || { echo "[lmg_evals] no deploy yaml in $EXPORT" >&2; exit 2; }
[ "$(basename "$yaml")" = h12.yaml ] || mv "$yaml" "$OUT/policy/h12.yaml"
cat > "$OUT/lmg_evals_compose.yml" <<EOF
# evals/deploy/golem/run.sh: the export over policies/h12, and this repo's evals/ for the driver
services:
  ros:
    volumes:
      - {type: bind, source: "$REPO/evals", target: /home/code/lmg_evals/evals, read_only: true}
EOF
[ "$CONTROLLER" = split ] || printf '      - {type: bind, source: "%s", target: /home/code/core_ws/src/%s, read_only: true}\n' "$OUT/policy" "$POLICY" >> "$OUT/lmg_evals_compose.yml"
if [ -n "${IMU_CALIBRATION_FILE:-}" ] && [ "$CONTROLLER" != split ]; then
    cal=$(cd "$(dirname "$IMU_CALIBRATION_FILE")" && pwd)/$(basename "$IMU_CALIBRATION_FILE")
    printf '      - {type: bind, source: "%s", target: /home/code/core_ws/src/%s/config/imu_calibration.yaml, read_only: true}\n' \
        "$cal" "${POLICY%%/*}" >> "$OUT/lmg_evals_compose.yml"
fi
COMPOSE+=(-f "$OUT/lmg_evals_compose.yml")
{
    echo "golem_commit: $(git -C "$GOLEM" rev-parse HEAD)"
    echo "golem_branch: $(git -C "$GOLEM" rev-parse --abbrev-ref HEAD)"
    echo "controller_commit: $(git -C "$GOLEM" log -1 --format=%H -- "core_ws/src/${POLICY%%/*}" 2>/dev/null)"
    echo "export: $EXPORT"
    echo "part: $PART"
    [ -z "${SKILLS_ARGS:-}" ] || echo "skills_args: $SKILLS_ARGS"
    echo "controller: $CONTROLLER"
    echo "arm_guard: $ARM_GUARD"
    [ "$CONTROLLER" = split ] && echo "ticks: of both nodes, reported" || echo "ticks: recorded"
    echo "imu_calibration_file: ${IMU_CALIBRATION_FILE:-the one in GOLEM}"
    echo "sim_args: $LMG_SIM_ARGS"
} > "$OUT/lmg_evals.yaml"

# the arm goals the driver sends (an export that takes them), and the unsafe ones that must be stopped: goals.py
[ "$PART" != program ] || (cd "$REPO" && ${SCORE_PYTHON:-python3} -m evals.deploy.golem.goals "$EXPORT" "$OUT/arm_goals.npz")

echo "[lmg_evals] DDS domain $ROS_DOMAIN_ID, output in $OUT"
sim_test_build_ros
sim_test_start_sim test_lmg_explore.py "${SIM_ENV[@]}"
echo "[lmg_evals] sim up; starting $LAUNCH"
sim_test_run_ros 1500 "$LAUNCH_ENV ros2 launch $LAUNCH start_position_verified:=true use_rviz:=false $LAUNCH_ARGS > /out/launch.log 2>&1 &
    LAUNCH=\$!
    PYTHONPATH=/home/code/lmg_evals:\$PYTHONPATH CONTROLLER=$CONTROLLER ROWS='${ROWS:-}' ROWS_TIMES='${ROWS_TIMES:-}' SKILLS_ARGS='${SKILLS_ARGS:-}' python3 -u /home/code/lmg_evals/evals/deploy/golem/$DRIVE --out /out
    rc=\$?
    touch /out/stop
    for _ in \$(seq 1 60); do [ -e /out/contacts.json ] && break; sleep 1; done
    kill -INT \$LAUNCH
    wait \$LAUNCH
    exit \$rc"
sim_test_stop_sim
# the legs' places in the recorded qpos, by the sim's own mujoco (model.mjb is its version's format)
"${COMPOSE[@]}" run --rm -T --no-deps robocasa python3 -c "
import json, mujoco
m = mujoco.MjModel.from_binary_path('/out/model.mjb')
names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or '' for j in range(m.njnt)]
json.dump({n: int(m.jnt_qposadr[j]) for j, n in enumerate(names) if n}, open('/out/joint_qpos.json', 'w'))
" > "$OUT/joint_qpos.log" 2>&1 || echo "[lmg_evals] could not read the joints' places (see joint_qpos.log)" >&2
# what the arms did against the paths the planner had checked: with golem_ompl's own model of the robot, in the ros image
if [ "$PART" = planned ]; then
    "${COMPOSE[@]}" run --rm -T --no-deps ros bash -c "source /opt/ros/humble/setup.bash && source /home/code/core_ws/install/setup.bash &&
        PYTHONPATH=/home/code/lmg_evals:\$PYTHONPATH python3 -u /home/code/lmg_evals/evals/deploy/golem/planned.py --measure --out /out" \
        > "$OUT/measure.log" 2>&1 || echo "[lmg_evals] could not measure the moves (see measure.log)" >&2
fi
# the containers wrote as root
"${COMPOSE[@]}" run --rm -T --no-deps --entrypoint chown robocasa -R "$(id -u):$(id -g)" /out >/dev/null 2>&1 || true
set +e
(cd "$REPO" && ${SCORE_PYTHON:-python3} -m evals.deploy.golem.$SCORE --out "$OUT") | tee "$OUT/score.log"
REPORT_RC=${PIPESTATUS[0]}
set -e
[ "$DRIVE_RC" = 0 ] && [ "$REPORT_RC" = 0 ]
