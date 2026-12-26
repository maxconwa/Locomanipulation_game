"""Training for short, accurate moves: three variants of the paper task, each adding to the one before. The default is none
of it: cfg then has no "short_moves" key and no code path below is entered.

1  Practice. From `start_steps` after the warm start's end a share of the moving commands are short moves (/skill/step's
   speeds and lengths, every direction), each followed by a stop. The target stays where the move should have ended through
   that stop; without this it jumps to the robot as the stop begins, and no reward sees the miss. And on a slow command
   standing still earns no speed reward (rewards.track_velocity_cycle_exp).
2  Distance pays: pose_target_linear three times as strong and out to twice the distance; the critic sees the distance.
3  The legs' policy sees it too, as odometry would report it (velocity.VelocityCommand.odometry). A policy trained this way
   needs that input from the robot's controller.

The rewards change over `ramp_steps`, from the same moment as the practice."""
import copy

PRACTICE = dict(
    start_steps=20000, ramp_steps=10000, share=0.4,       # share: of the moving commands
    turn_share=0.25, axis_share=0.33,                     # turns on the spot; walks along one of the 8 directions of get_steps
    speed=(0.1, 0.3), length_s=(0.5, 6.6),                # length: log-uniform, median 1.8 s (/skill/step's: 0.5 to 6.6, median 2.0)
    yaw_share=0.5, yaw=0.3,                               # walks that also turn, by up to this rate
    turn_speed=(0.2, 0.5), turn_length_s=(0.4, 1.6),
    stop_s=(2.3, 5.0))
STILL = {"lin_xy": dict(min_speed=0.05, floor=0.3), "ang_z": dict(min_speed=0.1, floor=0.3)}
FAR = dict(gain=3.0, pos_cap=0.6)
DISTANCE = dict(pos_cap=0.6, yaw_cap=1.0)                 # m and rad: where the inputs are cut
ODOMETRY = dict(every=10, delay_steps=(5, 15), noise=(0.005, 0.005, 0.005), offset=(0.01, 0.01, 0.01), offset_s=5.0, blind=0.2)
# every: policy steps between two readings (10 Hz); noise: m, m, rad on each reading; offset: the standard deviation of a slow
# error that forgets itself over offset_s, so it doesn't grow with the distance; blind: the share of episodes with the input at 0.
# Rate, delay and offset follow GOLEM 4090's simulator runs with FAST-LIO (10 Hz, read at most 0.13 s late, 1.3 / 0.6 cm off
# after 8 s and no more after 35 s); the noise and everything about yaw are assumed, and nothing is from the real robot.


def planned_end(enabled_at: int, after: int, rollout: int, cap: int) -> int:
    """The run's last step: the end of the rollout that is `after` steps past the warm start's end, at most cap's."""
    return min(-(-(enabled_at + after) // rollout), -(-cap // rollout)) * rollout


def apply(cfg: dict, variant: int) -> dict:
    if variant not in (1, 2, 3):
        raise ValueError(f"variant {variant}")
    cfg = copy.deepcopy(cfg)
    legs = cfg["rewards"]["legs"]
    cfg["short_moves"] = {"variant": variant, **PRACTICE, "distance": dict(DISTANCE), "odometry": dict(ODOMETRY) if variant == 3 else None}
    for name in ("track_lin_vel_xy", "track_ang_vel_z"):
        p = legs[name]["params"]
        p["still"] = dict(STILL[p["component"]])
    observation = lambda f: {"func": f"locomanipulation_mjx.observations:{f}", "params": {}, "modifiers": None, "noise": None,  # noqa: E731
                             "clip": None, "scale": None, "history_length": 0, "flatten_history_dim": True}
    if variant >= 2:
        legs["pose_target_linear"]["params"]["far"] = dict(FAR)
        cfg["observations"]["critic"]["target_distance"] = observation("target_distance")  # last, so that it can be cut off again
    if variant == 3:
        cfg["observations"]["legs"]["target_odometry"] = observation("target_odometry")
    return cfg
