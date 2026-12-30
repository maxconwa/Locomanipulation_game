"""Training options against the real robot's standing sway (2026-12-28), each off by default: wider draws of what may cause it, and long stands.

The paper task replaces every velocity command and every pair of hand goals after 4 to 8 s, so a rocking of .7 to 1.1 Hz that lasts for a minute never
gets the time to show. A long stand keeps the zero command for `long_s`, and the first pair of hand goals drawn in it until the stand ends."""
LONG_S = (15.0, 30.0)
SHOVE_S = (0.1, 0.4)


def apply(cfg: dict, pitch_bias: float = 0.0, imu_lag: float = 0.0, delay=None, ankle_friction=None, leg_friction=None, contact_tc=None, ankle_spring=None, ankle_spring_share: float = 0.5,
          long_stands: float = 0.0, sway_cost: float = 1.0, shove=None, shoves_per_min: float = 4.0, max_lr: float = 0.0,
          imu_lead: float = 0.0, tremble_cost: float = 1.0, shove_back: float = 0.0, foot_shape=None, sym_memory: bool = False, sym_moving: bool = False) -> dict:
    """pitch_bias: deg, how far off the reported pitch may be either way. imu_lag: s, the IMU's orientation is up to this late. delay: (low, high) physics
    steps from the policy to the motors. *_friction: (low, high) times the measured Coulomb friction, on top of the task's scale. contact_tc: (low, high) s,
    how soft the feet's contacts are (MuJoCo's solref; its default .02). ankle_spring: (low, high) N m/rad between the ankle pitch motor, whose encoder
    reads its side, and the foot, for ankle_spring_share of the robots. long_stands: this share of the stands. sway_cost: times ang_vel_xy_standing's weight.
    shove: (low, high) N, a level push on the pelvis from any side for SHOVE_S, shoves_per_min times a minute, standing or walking. max_lr: no agent learns faster.
    imu_lead: s, the policy reads gravity's direction turned on by the unfiltered gyro times this: a policy that needs the same in its deploy.
    tremble_cost: times standing_action_rate's weight, which is charged on the legs' mean action, so without the exploration noise.
    shove_back: this share of the shoves push the robot backwards (within 30 deg), the others come from any side.
    foot_shape: (shift, lift) m: each robot's sole points up to `shift` off in x and y and up to `lift` higher, so that no policy fits one foot: what stood
    still on its place in turns here slid 4 cm/s in C MuJoCo and 7 cm/s in PhysX.
    sym_memory: the legs' left-right loss compares the robot and its mirror image with the memories their whole episode built up; main starts both empty
    every 48 steps, so a lean to one side that grows in the memory over a long walk or turn costs nothing there.
    sym_moving: that loss counts only while a velocity is asked for. A standing robot must be free to prefer a foot: alike on both sides it steps 1.4 s
    after a shove from the front instead of .5 s, and falls."""
    imu, own = cfg["lowstate_imu"], {}
    if pitch_bias:
        low, high = imu["quat_bias_deg"]["pitch"]
        imu["quat_bias_deg"]["pitch"] = [min(low, -pitch_bias), max(high, pitch_bias)]
    if imu_lag:
        imu["quat_lag_s"] = [imu["quat_lag_s"][0], max(imu["quat_lag_s"][1], imu_lag)]
    if delay:
        cfg["action_delay_range"] = [int(x) for x in delay]
    for name, value in (("ankle_friction", ankle_friction), ("leg_friction", leg_friction), ("contact_tc", contact_tc), ("ankle_spring", ankle_spring)):
        if value:
            if not 0 <= value[0] <= value[1]:
                raise ValueError(f"{name}: a low and a high value")
            own[name] = [float(x) for x in value]
    if foot_shape:
        if not (len(foot_shape) == 2 and 0 <= foot_shape[0] <= 0.03 and 0 <= foot_shape[1] <= 0.01):
            raise ValueError("foot_shape: (shift, lift) in metres, at most .03 and .01")
        own["foot_shape"] = [float(x) for x in foot_shape]
    if ankle_spring:
        raise NotImplementedError("the ankle on a spring: not in env.py yet")
        own["ankle_spring_share"] = float(ankle_spring_share)
    if long_stands:
        if not 0.0 < long_stands <= 1.0:
            raise ValueError("long_stands: a share of the stands")
        own["long_stands"], own["long_s"] = float(long_stands), list(LONG_S)
    if tremble_cost != 1.0:
        cfg["rewards"]["legs"]["standing_action_rate"]["weight"] *= tremble_cost
    if sway_cost != 1.0:
        cfg["rewards"]["legs"]["ang_vel_xy_standing"]["weight"] *= sway_cost
    if shove:
        if not 0 <= shove[0] <= shove[1] or not shoves_per_min > 0:
            raise ValueError("shove: a low and a high force, more than 0 times a minute")
        own["shove"] = {"force": [float(x) for x in shove], "seconds": list(SHOVE_S), "per_min": float(shoves_per_min)}
        if not 0.0 <= shove_back <= 1.0:
            raise ValueError("shove_back: a share of the shoves")
        if shove_back:
            own["shove"]["back"] = float(shove_back)
    if imu_lead:
        if not 0 < imu_lead <= 0.1:
            raise ValueError("imu_lead: seconds, at most .1")
        own["imu_lead"] = float(imu_lead)
    if max_lr:
        for rate in cfg["agent"]["agent"]["learning_rate_scheduler_kwargs"].values():
            rate["max_lr"] = min(rate["max_lr"], float(max_lr))
            if rate["max_lr"] < rate["min_lr"]:
                raise ValueError("max_lr: below an agent's min_lr")
        cfg["agent"]["agent"]["learning_rate"] = min(cfg["agent"]["agent"]["learning_rate"], float(max_lr))
    if sym_memory:
        own["sym_memory"] = True
    if sym_moving:
        own["sym_moving"] = True
    if own:
        cfg["steady"] = own
    return cfg
