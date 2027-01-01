"""DirectMARLEnv that runs Isaac Lab's managers inside, so manager-based mdp terms work unchanged.

DirectMARLEnv owns the step loop, the scene and the event manager; this class builds the other managers and maps
them onto the per-agent dicts:

    actions:      one ActionManager, the agents' terms concatenated in possible_agents order (cfg.agent_action_terms);
                  with cfg.action_delay_range each env's joint targets reach the robot that many physics substeps late,
                  with cfg.encoder_offset_rad less each env's encoder offsets (joint_noise.py)
    observations: agent -> its observation group; the env state is the `critic` group
    rewards:      body (legs, arms) -> its own RewardManager, floored at 0, plus termination_penalty on terminating
                  steps and golem_estop_penalty on the step a GOLEM e-stop trip starts, plus lambda_i x the other
                  body's task terms (cfg.reward_share_terms, floored at 0); the per-body streams go to the learner in
                  extras["reward_share"]. An agent's reward is the sum of its bodies' (cfg.agent_bodies): one body
                  each in the two-agent tasks, both for the whole-body agent, whose arms' reward counts times the
                  arm goals' ramp (cfg.warm_start_ramp_bodies: 0 through the warm start)
    dones:        one TerminationManager, shared (one body, one episode)

Each episode's length is drawn at its reset (cfg.episode_length_range_s). While training, the arms follow their
goals on the base controller alone, their actor not updated (policy_frozen; the whole-body agent's policy updated on
its leg action dimensions alone, policy_action_dims), until the legs follow their commands
(cfg.warm_start_*, _update_warm_start); then the arms' residual and the legs' share ramp in and the goal curriculum
starts. GolemEstopMonitor
(golem_safety.py) checks GOLEM's e-stops after every physics substep; trips are logged and charged, never end an
episode.
"""

from __future__ import annotations

import os
import torch
from collections.abc import Sequence

from isaaclab.envs import DirectMARLEnv
from isaaclab.managers import (
    ActionManager,
    CommandManager,
    CurriculumManager,
    ObservationManager,
    RewardManager,
    TerminationManager,
)
from locomanipulation_game.lab.math import quat_apply_inverse

from .golem_safety import JOINT_STOPS, GolemEstopMonitor
from .hip_roll_drive import HIP_ROLL_GROUP, reported_joint_state
from .imu_filter import GyroLowpass
from .mdp.warm_start_ramp import drive_rigid_prob, ramped_delay_range
from .joint_noise import per_joint
from .lowstate_imu import LowstateImu
from .smoothness import MeanActions
from .symmetry import LegsMirrorSpec
from .locomanip_marl_env_cfg import ARM_COMMAND, LocoManipMarlEnvCfg
from locomanipulation_game.lab.model import shape_friction
from locomanipulation_game.lab.robot import body_props, imu_reading, refresh_after_reset
from locomanipulation_game.lab.engines import ready
from locomanipulation_game.lab.motion import JointMotion, attach
from locomanipulation_game.lab.view import data as lab_data


class LocoManipMarlEnv(DirectMARLEnv):
    cfg: LocoManipMarlEnvCfg
    mean_actions: MeanActions | None = None  # (cfg.smoothness_on_mean_action; set in __init__)

    def __init__(self, cfg: LocoManipMarlEnvCfg, render_mode: str | None = None, **kwargs):
        cfg.sync_derived()
        super().__init__(cfg, render_mode, **kwargs)
        self._set_measured_joint_limits()
        ready(self)
        # how the joints move (lab/motion.py): what the encoders read (hip_roll_drive.reported_joint_state) and, with
        # cfg.one_joint_speed, everybody else; None: always the engine's own speed
        self.joint_motion = JointMotion(self.scene["robot"], self.physics_dt) if cfg.joint_vel_from_motion else None
        if cfg.one_joint_speed:
            attach(self.scene["robot"], self.joint_motion)
        print(f"[INFO] joint speeds: the encoders read {'the movement' if self.joint_motion else 'the engine'}, motors, critic,"
              f" rewards and safety check {'the movement' if cfg.one_joint_speed else 'the engine'}")
        self._set_soft_joint_limits()
        # each episode's own length in policy steps (cfg.episode_length_range_s; mdp.episode_limit_reached), drawn at
        # its reset; None: every episode max_episode_length (episode_length_range_s None)
        self.episode_limit = (torch.full((self.num_envs,), self.max_episode_length, device=self.device)
                              if cfg.episode_length_range_s is not None else None)

        # the torso IMU as /lowstate reports it (mdp.lowstate_gyro, mdp.lowstate_projected_gravity read it; before the
        # observation manager): one sample per physics substep, /lowstate's 500 Hz
        self.lowstate_imu = LowstateImu(self.cfg.lowstate_imu, self.cfg.gyro_lowpass_hz, self.physics_dt, self.num_envs,
                                        self.device)

        # After super() has started the sim, in ManagerBasedRLEnv.load_managers' order: observations read commands
        # and actions, rewards read terminations.
        self.command_manager = CommandManager(self.cfg.commands, self)
        print("[INFO] Command Manager: ", self.command_manager)
        self.action_manager = ActionManager(self.cfg.actions, self)
        print("[INFO] Action Manager: ", self.action_manager)
        self.observation_manager = ObservationManager(self.cfg.observations, self)
        print("[INFO] Observation Manager:", self.observation_manager)
        self.termination_manager = TerminationManager(self.cfg.terminations, self)
        print("[INFO] Termination Manager: ", self.termination_manager)
        # the bodies whose rewards the agents get, in possible_agents order (cfg.agent_bodies)
        self.bodies = [body for agent in self.cfg.possible_agents for body in self.cfg.agent_bodies[agent]]
        self.reward_managers = {
            body: RewardManager(getattr(self.cfg.rewards, body), self) for body in self.bodies
        }
        for agent, manager in self.reward_managers.items():
            print(f"[INFO] Reward Manager ({agent}): ", manager)
        self.curriculum_manager = CurriculumManager(self.cfg.curriculum, self)
        print("[INFO] Curriculum Manager: ", self.curriculum_manager)
        self._init_reward_share()
        self._robot = self.scene["robot"]
        # the hip rolls' series drive (cfg.hip_roll_drive; hip_roll_drive.py), whose rotors the encoders read; None:
        # rigid hip rolls
        self.hip_roll_drive = self._robot.actuators[HIP_ROLL_GROUP] if self.cfg.hip_roll_drive.enabled else None
        # the joint velocities as /lowstate reports them: the drivers' low-pass on cfg.joint_vel_lowpass_joints, one
        # sample per physics substep with the IMU's (mdp.joint_vel_rel_reported reads it; None: unfiltered)
        self.joint_vel_lowpass, self.joint_vel_lowpass_ids = None, []
        if self.cfg.joint_vel_lowpass_hz > 0.0:
            self.joint_vel_lowpass_ids = self._robot.find_joints(self.cfg.joint_vel_lowpass_joints)[0]
            self.joint_vel_lowpass = GyroLowpass(self.cfg.joint_vel_lowpass_hz, self.physics_dt, self.num_envs,
                                                 self.device, axes=len(self.joint_vel_lowpass_ids))
            print(f"[INFO] reported joint velocities low-passed at {self.cfg.joint_vel_lowpass_hz:g} Hz: "
                  + ", ".join(self._robot.joint_names[i] for i in self.joint_vel_lowpass_ids))
        # the warm start: the sport-mode gate's consecutive passing checks and the last check's metrics
        self._sport_streak = 0
        # the step the action_accel ramp started, the warm start's end (None: not yet); outside training a full ramp ago
        self._accel_started_at: int | None = None if self.cfg.training else -max(self.cfg.action_accel_ramp_steps, 0)
        self._sport_metrics: dict[str, float] = {}
        self._warm_start_log: dict[str, torch.Tensor] = {}
        self.golem_monitor = GolemEstopMonitor(self._robot, self.cfg.golem_estop, self.num_envs, self.device)
        self.golem_log: dict[str, torch.Tensor] = {}
        # this step's GOLEM e-stop trips (mdp.golem_estop) and the last step's, for the penalty on a trip's first step
        self.golem_tripped = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._golem_tripped_prev = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # the same per body: the envs where one of its own joints tripped (the torso is both's)
        self.golem_tripped_by = {body: torch.zeros_like(self.golem_tripped) for body in self.bodies}
        self._golem_tripped_by_prev = {body: torch.zeros_like(self.golem_tripped) for body in self.bodies}

        group_dims = self.observation_manager.group_obs_dim
        self.cfg.observation_spaces = {agent: group_dims[agent][0] for agent in self.cfg.possible_agents}
        self.cfg.state_space = group_dims["critic"][0]
        terms = [term for agent in self.cfg.possible_agents for term in self.cfg.agent_action_terms[agent]]
        if terms != list(self.action_manager.active_terms):
            raise ValueError(f"Agents' action terms {terms} are not the ActionManager's {self.action_manager.active_terms}")
        self.cfg.action_spaces = {
            agent: sum(self.action_manager.get_term(term).action_dim for term in self.cfg.agent_action_terms[agent])
            for agent in self.cfg.possible_agents
        }
        self._configure_env_spaces()
        print(
            f"[INFO] Spaces: observations {self.cfg.observation_spaces}, state {self.cfg.state_space},"
            f" actions {self.cfg.action_spaces}"
        )

        self._arm_command = self.command_manager.get_term(ARM_COMMAND)
        self._arm_command.goals_enabled = not self.cfg.training
        if not self.cfg.training:  # the whole goal set outside training, unless a saved state says otherwise
            self._arm_command.widening.scale = 1.0
        elif getattr(self.cfg, "log_dir", None):  # its runtime overrides (GoalWidenCfg)
            self._arm_command.widening.overrides_path = os.path.join(self.cfg.log_dir, "goal_widen.yaml")
        # the hip-roll drive's rigid share follows the arm goals' ramp: 1 through the warm start (training), its cfg
        # value after the ramp and outside training (cfg.hip_roll_drive.warm_start_rigid; drawn again at each reset)
        self._drive_ramped = self.hip_roll_drive is not None and self.cfg.hip_roll_drive.warm_start_rigid
        if self.cfg.state_checkpoint_path:
            print(f"[INFO] Curriculum state: {self.cfg.state_checkpoint_path}")
            self._load_state(torch.load(self.cfg.state_checkpoint_path, map_location=self.device, weights_only=False)["env_state"])

        self._obs_buf: dict[str, torch.Tensor] = {}

        # -- action delay: per action term, the last targets, newest first; per env, how many substeps late they apply
        self._env_ids = torch.arange(self.num_envs, device=self.device)
        self._delay_terms = [self.action_manager.get_term(name) for name in self.action_manager.active_terms]
        self._target_history: list[torch.Tensor] = []
        self._delay_back: list[torch.Tensor] = []
        # -- controller stalls (cfg.controller_stall_per_min): s left, s between targets, s since the last target
        self._stall_left_s, self._stall_gap_s, self._since_target_s = (
            torch.zeros(self.num_envs, device=self.device) for _ in range(3))
        if self.cfg.controller_stall_per_min and self.cfg.action_delay_range is None:
            raise ValueError("controller_stall_per_min needs action_delay_range (the targets' history)")
        self._substep = 0
        if self.cfg.action_delay_range is not None:
            low, high = self.effective_delay_range()
            max_high = max(self.cfg.action_delay_range[1],
                           self.cfg.action_delay_warm_start_range[1] if self.cfg.action_delay_warm_start_range else 0)
            self._delay_steps = torch.randint(low, high + 1, (self.num_envs,), device=self.device)
            self._refresh_delay_back()
            self._delay_left_s = self._draw_delay_time(self.num_envs)
            depth = -(-max_high // self.cfg.decimation)  # a delay of d substeps reaches back ceil(d / decimation) steps
            self._target_history = [
                lab_data(self._robot).joint_pos[:, term._joint_ids].unsqueeze(1).repeat(1, depth + 1, 1).clone()
                for term in self._delay_terms
            ]
            ws = self.cfg.action_delay_warm_start_range
            ramp_note = f" (ramping from {ws[0]}-{ws[1]} after warm-start)" if (ws is not None and self.cfg.training) else ""
            print(f"[INFO] Action delay: {self.cfg.action_delay_range[0]}-{self.cfg.action_delay_range[1]} physics "
                  f"substeps per env{ramp_note}, drawn at each reset"
                  + (f" and again every {self.cfg.action_delay_redraw_s} s" if self.cfg.action_delay_redraw_s else ""))

        # -- the joint encoders' offsets (cfg.encoder_offset_rad, joint_noise.py), per env and robot joint, drawn at each
        # reset: the actors read angle + offset (mdp.joint_pos_rel_measured), the motors put the joints at target - offset
        self.encoder_offset: torch.Tensor | None = None
        self._step_targets: list[torch.Tensor] = []
        if self.cfg.encoder_offset_rad:
            self._encoder_offset_range = torch.tensor(
                per_joint(self._robot.joint_names, self.cfg.encoder_offset_rad, 0.0), device=self.device)
            self.encoder_offset = torch.zeros(self.num_envs, len(self._robot.joint_names), device=self.device)
            named = {n: r for n, r in zip(self._robot.joint_names, self._encoder_offset_range.tolist()) if r > 0.0}
            print(f"[INFO] Encoder offsets, uniform +- rad per reset: {named}")

        # -- the pre-pose resets' gantry (mdp.prepose_reset, the events' prepose term; None without it)
        prepose = getattr(self.cfg.events, "prepose", None)
        self._prepose = self.event_manager.get_term_cfg("prepose").func if prepose is not None else None

        # -- the legs' target rate drives the torso IMU's vibration
        self._legs_term = self.action_manager.get_term("joint_pos")
        self._prev_leg_target = self._legs_term._applied.clone()

        # -- the policies' mean actions, for the smoothness terms charged on them (cfg.smoothness_on_mean_action)
        self.mean_actions: MeanActions | None = None
        if self.cfg.smoothness_on_mean_action:
            self.mean_actions = MeanActions(
                {agent: self.cfg.action_spaces[agent] for agent in self.cfg.possible_agents},
                self.cfg.smoothness_on_mean_action, self.num_envs, self.cfg.clip_actions, self.device)
            print(f"[INFO] Action smoothness terms on the policy's mean action: {self.cfg.smoothness_on_mean_action}")
        print(f"[INFO] Torso IMU (/lowstate): {self.cfg.lowstate_imu}; gyro low-pass {self.cfg.gyro_lowpass_hz:g} Hz")

    """
    DirectMARLEnv hooks.
    """

    def _pre_physics_step(self, actions: dict[str, torch.Tensor]) -> None:
        self.actions = actions
        if self.mean_actions is not None:
            self.mean_actions.step()
            if self.mean_actions.missed == 1:
                print("[WARN] smoothness_on_mean_action: a step without the policies' mean actions (the learner sends"
                      " them: recurrent.RecurrentMAPPO.act); such steps are charged on the sampled action")
        joint_action = torch.cat([actions[agent] for agent in self.cfg.possible_agents], dim=1)
        check_every = int(getattr(self.cfg, "finite_check_interval", 1) or 0)
        if check_every > 0 and (self.common_step_counter % check_every == 0):
            if not torch.isfinite(joint_action).all():
                # a NaN joint target hangs the PhysX solver
                raise RuntimeError(f"Non-finite actions at step {self.common_step_counter}")
        self.action_manager.process_action(joint_action.clamp(-self.cfg.clip_actions, self.cfg.clip_actions))
        target = self._legs_term.processed_actions
        self.lowstate_imu.target_rate = (target - self._prev_leg_target).square().mean(dim=1).sqrt()
        self._prev_leg_target = target.clone()
        self._redraw_delays()
        # the policies observe what they asked for (applied_actions); the robot gets it _delay_steps substeps late
        held = self._stalled()
        for term, history in zip(self._delay_terms, self._target_history):
            history[:] = history.roll(1, dims=1)
            history[:, 0] = term.processed_actions
            if held is not None:  # no new target from a stalled controller: the one before stands
                history[:, 0] = torch.where(held.unsqueeze(1), history[:, 1], history[:, 0])
        if self.encoder_offset is not None and not self._target_history:
            # the step's own targets, which _apply_action offsets at every substep
            self._step_targets = [term.processed_actions.clone() for term in self._delay_terms]
        self._substep = 0

    def _apply_action(self) -> None:
        if self._substep > 0:
            # the IMU sample the previous substep left; the step's last one is taken in _get_observations
            self._sample_imu()
            # the state the previous substep left (mdp.golem_estop checks the last one's; at substep 0 that is the
            # state it has already checked: a second look counted its trip on this step too, and the stale flag then
            # hid the next real trip's start from the penalty)
            self.golem_monitor.update()
        if self._target_history:
            # substep k of this policy step applies the targets of ceil((d - k) / decimation) policy steps ago
            back = self._delay_back[self._substep]
            rows = self._env_ids
            for term, history in zip(self._delay_terms, self._target_history):
                term._processed_actions = self._at_motor(term, history[rows, back])
        else:
            for term, target in zip(self._delay_terms, self._step_targets):
                term._processed_actions = self._at_motor(term, target)
        if self._prepose is not None and self._substep == 0:
            # the rope's force, set once per policy step and held over its substeps (set every substep it cost ~6 ms
            # each, ~30 ms per step, about a fifth of the step; the rope's ~1 Hz dynamics don't need 500 Hz)
            self._prepose.apply_support(self.episode_length_buf * self.step_dt)
        self._substep += 1
        self.action_manager.apply_action()

    def _stalled(self) -> torch.Tensor | None:
        """Once per policy step: (num_envs,) whether the controller sends no new target in this step
        (cfg.controller_stall_per_min), or None without stalls."""
        rate = self.cfg.controller_stall_per_min
        if not rate or (self.cfg.training and not self._arm_command.goals_enabled):
            return None
        draw = lambda span: span[0] + (span[1] - span[0]) * torch.rand(self.num_envs, device=self.device)  # noqa: E731
        starts = (self._stall_left_s <= 0.0) & (torch.rand(self.num_envs, device=self.device) < rate / 60.0 * self.step_dt)
        self._stall_left_s = torch.where(starts, draw(self.cfg.controller_stall_s), self._stall_left_s - self.step_dt)
        self._stall_gap_s = torch.where(starts, draw(self.cfg.controller_stall_gap_s), self._stall_gap_s)
        self._since_target_s = torch.where(starts, torch.zeros_like(self._since_target_s), self._since_target_s + self.step_dt)
        stalled = self._stall_left_s > 0.0
        due = self._since_target_s >= self._stall_gap_s - 0.5 * self.step_dt
        self._since_target_s = torch.where(due, torch.zeros_like(self._since_target_s), self._since_target_s)
        return stalled & ~due

    def _draw_delay_time(self, count: int) -> torch.Tensor | None:
        """(count,) s until the next draw of the action delay within an episode (cfg.action_delay_redraw_s), or None."""
        if not self.cfg.action_delay_redraw_s:
            return None
        low, high = self.cfg.action_delay_redraw_s
        return low + (high - low) * torch.rand(count, device=self.device)

    def _redraw_delays(self) -> None:
        """Once per policy step: draw a new action delay for the envs whose time has run out, and their next time."""
        if not self._target_history or self._delay_left_s is None:
            return
        self._delay_left_s -= self.step_dt
        due = self._delay_left_s <= 0.0
        low, high = self.effective_delay_range()
        drawn = torch.randint(low, high + 1, (self.num_envs,), device=self.device)
        self._delay_steps = torch.where(due, drawn, self._delay_steps)
        self._delay_left_s = torch.where(due, self._draw_delay_time(self.num_envs), self._delay_left_s)
        self._refresh_delay_back()

    def _refresh_delay_back(self) -> None:
        """Precompute the history lookup index per physics substep (ceil((delay_steps - k) / decimation))."""
        dec = self.cfg.decimation
        self._delay_back = [
            torch.div((self._delay_steps - k).clamp(min=0) + dec - 1, dec, rounding_mode="floor")
            for k in range(dec)
        ]

    def _at_motor(self, term, target: torch.Tensor) -> torch.Tensor:
        """The joint angles a term's targets put the joints at: the motor holds its measured angle (angle + its
        encoder offset) at the target, so the joint settles at target - offset."""
        return target if self.encoder_offset is None else target - self.encoder_offset[:, term._joint_ids]

    def _get_dones(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        self.termination_manager.compute()
        terminated = self.termination_manager.terminated
        time_outs = self.termination_manager.time_outs
        self._update_warm_start()
        return (
            {agent: terminated for agent in self.cfg.possible_agents},
            {agent: time_outs for agent in self.cfg.possible_agents},
        )

    def _get_rewards(self) -> dict[str, torch.Tensor]:
        terminated = self.termination_manager.terminated.float()
        # a GOLEM e-stop trip costs the body whose joint tripped golem_estop_penalty once, on its first step, after the
        # floor as a fall's penalty does. The other body pays nothing for it
        new_trip = self.golem_tripped & ~self._golem_tripped_prev
        self._golem_tripped_prev = self.golem_tripped.clone()
        self.golem_log["Safety/trip_starts"] = new_trip.float().mean()
        trip_cost, new_trips = {}, {}
        for agent, tripped in self.golem_tripped_by.items():
            new = tripped & ~self._golem_tripped_by_prev[agent]
            self._golem_tripped_by_prev[agent] = tripped.clone()
            trip_cost[agent] = self.cfg.golem_estop_penalty * new.float()
            self.golem_log[f"Safety/trip_starts_{agent}"] = new.float().mean()
            new_trips[agent] = new
        self._update_goal_widening(new_trips.get("legs"))
        own, track = {}, {}
        check_every = int(getattr(self.cfg, "finite_check_interval", 1) or 0)
        check_nan = check_every > 0 and (self.common_step_counter % check_every == 0)
        for agent, manager in self.reward_managers.items():
            reward = manager.compute(dt=self.step_dt)
            if check_nan and torch.isnan(reward).any():
                bad = torch.isnan(manager._step_reward).any(dim=0).nonzero(as_tuple=True)[0].tolist()
                raise RuntimeError(f"NaN in {agent} reward terms {[manager._term_names[i] for i in bad]}")
            own[agent] = torch.clamp(reward, min=0.0) + self.cfg.termination_penalty * terminated + trip_cost[agent]
            # the agent's task terms as its manager added them this step: _step_reward holds value x weight, the
            # manager's total value x weight x dt. Floored at 0: the arms' capped linear position term takes their
            # sum below 0 with the wrists far off the goal
            ids = self._share_terms[agent]
            track[agent] = (manager._step_reward[:, ids].sum(dim=1) * self.step_dt).clamp(min=0.0)
        # this episode's lambdas: read before the auto-reset, which draws the next episode's on a done step
        lam = {body: self.effective_lambda(body) for body in self.bodies}
        body_rewards = {}
        for body in self.bodies:
            other = self._share_other[body]
            body_rewards[body] = own[body] + lam[body] * track[other]
            self._share_sums[f"tracking/{body}"] += track[body]
            self._share_sums[f"{body}/share_of_{other}_tracking"] += lam[body] * track[other]
        # for the learner (recurrent.RewardShareMAPPO): R_i = own_i + lambda_i track_j, per body
        self.extras.setdefault("reward_share", {}).update(own=own, track=track, **{"lambda": lam})
        # a body in cfg.warm_start_ramp_bodies counts times the arm goals' ramp: 0 through the warm start
        ramp = self._arm_command.goal_ramp
        return {agent: sum(body_rewards[body] * (ramp if body in self.cfg.warm_start_ramp_bodies else 1.0)
                           for body in self.cfg.agent_bodies[agent])
                for agent in self.cfg.possible_agents}

    def _get_observations(self) -> dict[str, torch.Tensor]:
        # the last substep's IMU sample (after a reset, the refreshed reading the model restarts from)
        self._sample_imu()
        # while training, the curriculum state every cfg.state_save_every steps
        if (self.cfg.training and self.common_step_counter % self.cfg.state_save_every == 0
                and getattr(self.cfg, "log_dir", None)):
            self.save_state()
        self.command_manager.compute(dt=self.step_dt)
        # the lambdas of the state observed now (after a reset: the new episode's), for the learner's last values
        self.extras.setdefault("reward_share", {})["lambda_next"] = {
            body: self.effective_lambda(body) for body in self.bodies}
        groups = list(self.cfg.possible_agents) + ["critic"]
        self._obs_buf = {g: self.observation_manager.compute_group(g) for g in groups}
        self.extras.setdefault("log", {}).update(self._warm_start_log)
        if self._arm_command._cur_log:  # the goal curriculum's last judgement
            self.extras["log"].update({k: torch.tensor(v, device=self.device)
                                       for k, v in self._arm_command._cur_log.items()})
        self.extras["log"].update(self.golem_log)
        return {agent: self._obs_buf[agent] for agent in self.cfg.possible_agents}

    def _get_states(self) -> torch.Tensor:
        # computed in _get_observations, which step() and reset() call before state()
        return self._obs_buf["critic"]

    def _reset_idx(self, env_ids: Sequence[int]):
        # ManagerBasedRLEnv._reset_idx's order: curriculum before the scene reset, managers after
        self.curriculum_manager.compute(env_ids=env_ids)
        super()._reset_idx(env_ids)  # scene, reset events, episode_length_buf
        if self.episode_limit is not None:
            ids = torch.as_tensor(env_ids, device=self.device)
            seconds = torch.empty(len(ids), device=self.device).uniform_(*self.cfg.episode_length_range_s)
            steps = torch.ceil(seconds / self.step_dt)
            self.episode_limit[ids] = steps.clamp(max=self.max_episode_length).long()
        if self.hip_roll_drive is not None:  # the reset events wrote the joints; the first observation reads the rotors
            if self._drive_ramped:  # the rigid flags drawn again from the warm start's share (place() follows)
                self.hip_roll_drive.redraw_rigid(env_ids, self.hip_roll_rigid_prob)
            ids = self.hip_roll_drive.joint_indices
            self.hip_roll_drive.place(env_ids, lab_data(self._robot).joint_pos[env_ids][:, ids],
                                      lab_data(self._robot).joint_vel[env_ids][:, ids])
        self._refresh_sensors_after_reset(env_ids)
        self.lowstate_imu.reset(env_ids)
        if self.joint_motion is not None:
            self.joint_motion.restart(env_ids)
        if self.joint_vel_lowpass is not None:
            self.joint_vel_lowpass.reset(env_ids)
        if getattr(self, "encoder_offset", None) is not None:
            ids = torch.as_tensor(env_ids, device=self.device)
            span = self._encoder_offset_range
            self.encoder_offset[ids] = (2.0 * torch.rand(len(ids), len(span), device=self.device) - 1.0) * span
        self.golem_monitor.reset(env_ids)
        self._golem_tripped_prev[env_ids] = False
        for prev in self._golem_tripped_by_prev.values():
            prev[env_ids] = False

        log = {}
        log.update(self.observation_manager.reset(env_ids))
        log.update(self.action_manager.reset(env_ids))
        if self.mean_actions is not None:
            self.mean_actions.reset(env_ids)
        self._prev_leg_target[env_ids] = self._legs_term._applied[env_ids]  # the measured pose, the first rate's base
        self._stall_left_s[env_ids] = 0.0
        if self._target_history:
            low, high = self.effective_delay_range()
            self._delay_steps[env_ids] = torch.randint(low, high + 1, (len(env_ids),), device=self.device)
            if self._delay_left_s is not None:
                self._delay_left_s[env_ids] = self._draw_delay_time(len(env_ids))
            self._refresh_delay_back()
            for term, history in zip(self._delay_terms, self._target_history):
                history[env_ids] = lab_data(self._robot).joint_pos[env_ids][:, term._joint_ids].unsqueeze(1)
        for agent, manager in self.reward_managers.items():
            for key, value in manager.reset(env_ids).items():
                log[key.replace("Episode_Reward/", f"Episode_Reward/{agent}/", 1)] = value
        for key, total in self._share_sums.items():
            log[f"Episode_Reward/{key}"] = total[env_ids].mean() / self.max_episode_length_s
            total[env_ids] = 0.0
        log.update(self.curriculum_manager.reset(env_ids))
        log.update(self.command_manager.reset(env_ids))
        for body in self.bodies:  # the new episodes' draws
            log[f"RewardShare/lambda_{body}"] = self.reward_share.lambda_of(body)[env_ids].mean()
        if self._prepose is not None:
            log.update(self._hand_over(torch.as_tensor(env_ids, device=self.device)))
        log.update(self.event_manager.reset(env_ids))
        log.update(self.termination_manager.reset(env_ids))
        # skrl logs only one-element tensors; the managers also return floats
        self.extras["log"] = {
            key: value if isinstance(value, torch.Tensor) else torch.tensor(float(value), device=self.device)
            for key, value in log.items()
        }

    def effective_lambda(self, body: str) -> torch.Tensor:
        """(num_envs,): the body's lambda as its reward uses it: the drawn one (which its agent observes), times the
        arm goals' ramp (0 through the warm start, then 0 -> 1; 1 outside training) for the bodies in
        cfg.reward_share_ramp_agents."""
        lam = self.reward_share.lambda_of(body).clone()
        if body in self.cfg.reward_share_ramp_agents:
            lam *= self._arm_command.goal_ramp
        return lam

    def set_policy_mean_actions(self, means: dict[str, torch.Tensor]):
        """The policies' deterministic mean actions for the coming step, per agent (the learner calls it before each
        step: recurrent.RecurrentMAPPO.act); kept only when cfg.smoothness_on_mean_action names an agent."""
        if self.mean_actions is not None:
            self.mean_actions.set(means)

    def policy_frozen(self, agent: str) -> bool:
        """The learner leaves this agent's actor as it is for now: while training, the agents in
        cfg.warm_start_frozen_policies until the warm start ends (the gate, its deadline, or a resumed state past
        it)."""
        return (self.cfg.training and agent in self.cfg.warm_start_frozen_policies
                and not self._arm_command.goals_enabled)

    def policy_action_dims(self, agent: str) -> list | None:
        """The action dimensions the learner updates this agent's policy on for now, as runs [[include, count], ...]
        in action order (recurrent.RecurrentMAPPO.policy_action_dims), or None for all of them: while training,
        cfg.warm_start_policy_action_dims' for the agent until the warm start ends (the gate, its deadline, or a
        resumed state past it), as policy_frozen."""
        if self.cfg.training and not self._arm_command.goals_enabled:
            return self.cfg.warm_start_policy_action_dims.get(agent)
        return None

    @property
    def shares_rewards(self) -> bool:
        """Whether the learner is the reward share's (recurrent.RewardShareMAPPO, two-head critics): one agent per
        body. The whole-body agent's bodies have their lambdas pinned at 0 and a plain critic."""
        return all(len(self.cfg.agent_bodies[agent]) == 1 for agent in self.cfg.possible_agents)

    def _init_reward_share(self):
        """Each body's reward adds its lambda (mdp.RewardShareCommand) times the other body's task terms
        (cfg.reward_share_terms, in the other's own reward manager): here, the terms' indices and the episode sums
        logged at resets."""
        self.reward_share = self.command_manager.get_term("reward_share")
        agents = list(self.bodies)
        if len(agents) != 2:
            raise ValueError(f"the reward share is between two bodies, not {agents}")
        self._share_other = {agents[0]: agents[1], agents[1]: agents[0]}
        self._share_terms = {}
        for agent in agents:
            names = list(self.cfg.reward_share_terms[agent])
            have = self.reward_managers[agent]._term_names
            missing = [n for n in names if n not in have]
            if missing:
                raise ValueError(f"reward_share_terms[{agent!r}]: {missing} are not in its reward manager ({have})")
            self._share_terms[agent] = torch.tensor([have.index(n) for n in names], dtype=torch.long, device=self.device)
        zeros = lambda: torch.zeros(self.num_envs, device=self.device)  # noqa: E731
        self._share_sums = {f"tracking/{a}": zeros() for a in agents}
        self._share_sums.update({f"{a}/share_of_{self._share_other[a]}_tracking": zeros() for a in agents})
        print(f"[INFO] Reward share: {self.reward_share}; each agent gets lambda x the other's"
              f" {dict(self.cfg.reward_share_terms)}")

    def _hand_over(self, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """At the pre-pose resets (mdp.prepose_reset), what lmg_deploy's reset hands the policies besides what every
        reset already does: a zero velocity command (and low-pass) until its next resample, and the targets before
        the first policy step at the default pose, the pre-pose's hold, not the measured one."""
        ids = env_ids[self._prepose.active[env_ids]]
        if len(ids) > 0:
            self.command_manager.get_term("base_velocity").stand(ids)
            default = lab_data(self._robot).default_joint_pos[ids]
            for term, history in zip(self._delay_terms, self._target_history):
                history[ids] = default[:, term._joint_ids].unsqueeze(1)
        prepose = self._prepose.active[env_ids].float()
        supported = (self._prepose.share0[env_ids] > 0.0).float()
        return {"Prepose/reset_share": prepose.mean(), "Prepose/supported_share": supported.mean()}

    def physx_body_props(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(masses (num_envs, bodies), material properties (num_envs, shapes, 3)) of the robot as PhysX holds them, on
        the CPU. Read once and kept when no reset event redraws them (the mass and friction draws at startup); read anew
        at every call otherwise. A read copies every env's values through the CPU (~10 ms at 4096 envs)."""
        cached = getattr(self, "_physx_props", None)
        if cached is not None:
            return cached
        props = (body_props(self._robot)["mass"], shape_friction(self._robot))
        redrawn = {"randomize_rigid_body_mass", "randomize_rigid_body_material"}
        reset_terms = self.event_manager._mode_term_cfgs.get("reset", [])
        names = {getattr(c.func, "__name__", type(c.func).__name__) for c in reset_terms}
        if not names & redrawn:
            self._physx_props = props
        return props

    @property
    def encoder_joint_vel(self) -> torch.Tensor | None:
        """The joint speeds the encoders read, (N, joints); None: the engine's."""
        return None if self.joint_motion is None else self.joint_motion.vel

    def _sample_imu(self):
        """One /lowstate IMU sample of the current physics state (lowstate_imu.LowstateImu.sample)."""
        self.lowstate_imu.sample(*imu_reading(self))
        if self.joint_vel_lowpass is not None:  # the drivers' velocity low-pass, sampled with the IMU
            joint_vel = reported_joint_state(self, lab_data(self._robot).joint_pos, lab_data(self._robot).joint_vel)[1]
            self.joint_vel_lowpass(joint_vel[:, self.joint_vel_lowpass_ids])

    def support_share(self) -> torch.Tensor:
        """Per env, the share of the robot's weight a pre-pose gantry carries now (mdp.prepose_reset; 0 without it)."""
        if self._prepose is None:
            return torch.zeros(self.num_envs, device=self.device)
        return self._prepose.support_share(self.episode_length_buf * self.step_dt)

    """
    The warm start.
    """

    def _update_warm_start(self):
        """End the warm start (the arm command's goals_enabled: the arms' residual and the legs' share ramp in, the
        goal curriculum starts, the frozen actors train) once the legs follow their commands, the gate passing
        (_sport_gate), or at cfg.warm_start_deadline_steps; the legs' action_accel penalty starts its ramp at the
        same step (cfg.action_accel_ramp_steps)."""
        cfg = self.cfg
        sport = self._sport_gate()  # every check, so the metrics are logged before and after the goals start
        deadline = 0 < cfg.warm_start_deadline_steps <= self.common_step_counter
        if self._accel_started_at is None and (sport or deadline):
            self._accel_started_at = self.common_step_counter
            print(f"[INFO] action_accel ramps in from step {self.common_step_counter}"
                  f"{' (the tracking gate passed)' if sport else ' (deadline)'} over {cfg.action_accel_ramp_steps} steps")
        self._warm_start_log["Curriculum/action_accel_scale"] = torch.tensor(self.action_accel_scale, device=self.device)
        if self.cfg.action_delay_range is not None:
            d_lo, d_hi = self.effective_delay_range()
            self._warm_start_log["Curriculum/action_delay_low"] = torch.tensor(float(d_lo), device=self.device)
            self._warm_start_log["Curriculum/action_delay_high"] = torch.tensor(float(d_hi), device=self.device)
        self._warm_start_log["Curriculum/leg_lowpass_alpha"] = torch.tensor(
            float(self._legs_term.effective_lowpass_alpha), device=self.device)
        arm = self._arm_command
        if not arm.goals_enabled and (sport or deadline):
            arm.goals_enabled = True
            arm.goals_enabled_at = self.common_step_counter  # the ramps (ArmTargetsCommand.goal_ramp) start here
            metrics = ", ".join(f"{k} {v:.3f}" for k, v in self._sport_metrics.items() if not k.startswith("n_"))
            print(f"[INFO] Warm start over at step {self.common_step_counter}{' (deadline)' if not sport else ''}:"
                  f" tracking metrics {metrics or 'none yet'}; the arms' residual and the legs' share ramp in")
        self._warm_start_log["Curriculum/arm_goals_enabled"] = torch.tensor(float(arm.goals_enabled), device=self.device)
        if self.hip_roll_drive is not None:
            self._warm_start_log["Curriculum/hip_roll_rigid_prob"] = torch.tensor(
                self.hip_roll_rigid_prob if self._drive_ramped else self.cfg.hip_roll_drive.rigid_prob,
                device=self.device)
            self._warm_start_log["Curriculum/hip_roll_rigid_share"] = self.hip_roll_drive.rigid.float().mean()

    def _update_goal_widening(self, new_leg_trips: torch.Tensor | None):
        """Feed the arm goals' performance-gated widening (ArmTargetsCommandCfg.goal_widen) this step's falls and new
        leg e-stop trips, once the warm start is over and the arms' residual and action_accel are at full weight (the
        baseline is then the legs under everything but the wider goals); log its state."""
        arm = self._arm_command
        widening = arm.widening
        if not (widening.enabled and self.cfg.training):
            return
        eligible = arm.goals_enabled and arm.goal_ramp >= 1.0 and self.action_accel_scale >= 1.0
        fell = self.termination_manager.get_term("fell")
        trips = new_leg_trips.sum() if new_leg_trips is not None else 0
        age = self.episode_length_buf.float() * self.step_dt  # s, this step's (the done envs' at their end)
        young = age < widening.cfg.young_age_s
        judged = widening.observe(fell.sum(), trips, self.num_envs, self._sport_metrics.get("cos"), eligible,
                                  age=age.mean(), falls_young=(fell & young).sum(), envs_young=young.sum())
        if judged:
            print(f"[INFO] goal widening at step {self.common_step_counter}: {widening.last},"
                  f" scale {widening.scale:.2f}, baseline {widening.baseline}")
        if judged or "Curriculum/goal_widen_scale" not in self._warm_start_log:  # the log holds the last values
            # the goal set the draws use now (Metrics/arm_targets/goal_* are logged at episode resets only)
            log = dict(widening.log(self.step_dt), **{"Curriculum/goal_select_scale": arm.goal_select_scale,
                                                      "Curriculum/goal_cone_box_share": arm.goal_cone_box_share()})
            for key, value in log.items():
                self._warm_start_log[key] = torch.tensor(value, device=self.device)

    @property
    def hip_roll_rigid_prob(self) -> float:
        """The share of envs whose hip rolls are drawn rigid at a reset now (cfg.hip_roll_drive.warm_start_rigid): 1
        through the warm start, down to cfg.hip_roll_drive.rigid_prob with the arm goals' goal_ramp after it."""
        return drive_rigid_prob(self.cfg.hip_roll_drive.rigid_prob, self._arm_command.goal_ramp)

    def _sport_gate(self) -> bool:
        """Every cfg.warm_start_sport_every steps, the velocity command's tracking metrics (training's own commands,
        ModalVelocityCommand.sport_metrics) against the cfg.warm_start_* thresholds; True once
        cfg.warm_start_sport_checks checks in a row have passed. The thresholds can be changed while training: a
        warm_start_gate.yaml in the run's log dir, read at each check, overrides any of the cfg's warm_start_* fields
        it names (the arm goals still start only once)."""
        cfg = self.cfg
        if self.common_step_counter % cfg.warm_start_sport_every:
            return self._sport_streak >= cfg.warm_start_sport_checks
        self._read_gate_overrides()
        m = self.command_manager.get_term("base_velocity").sport_metrics()
        self._sport_metrics = m
        for key, value in m.items():
            self._warm_start_log[f"Metrics/sport/{key}"] = torch.tensor(value, device=self.device)
        passes = (m["turn_sense"] >= cfg.warm_start_min_turn_sense
                  and m["cos"] >= cfg.warm_start_min_sport_cos
                  and m["ang_err"] <= cfg.warm_start_max_ang_err
                  and m["lin_err"] <= cfg.warm_start_max_lin_err)  # nan compares False
        self._sport_streak = self._sport_streak + 1 if passes else 0
        self._warm_start_log["Curriculum/sport_gate_streak"] = torch.tensor(float(self._sport_streak), device=self.device)
        return self._sport_streak >= cfg.warm_start_sport_checks

    def _read_gate_overrides(self):
        log_dir = getattr(self.cfg, "log_dir", None)
        path = os.path.join(log_dir, "warm_start_gate.yaml") if log_dir else None
        if not path or not os.path.isfile(path):
            return
        import yaml

        try:
            with open(path) as f:
                values = yaml.safe_load(f) or {}
        except yaml.YAMLError as error:
            print(f"[WARN] {path}: {error}")
            return
        for key, value in values.items():
            if not key.startswith("warm_start_") or not hasattr(self.cfg, key):
                print(f"[WARN] {path}: no cfg field {key}")
                continue
            value = tuple(value) if isinstance(value, list) else value
            if getattr(self.cfg, key) != value:
                print(f"[INFO] Warm start gate: {key} {getattr(self.cfg, key)} -> {value} ({path})")
                setattr(self.cfg, key, value)

    """
    Curriculum state.
    """

    def effective_delay_range(self) -> tuple[int, int]:
        """Current inclusive (low, high) physics-substep delay bounds: ramped from action_delay_warm_start_range to
        action_delay_range via action_accel_scale while training, else action_delay_range directly."""
        target = self.cfg.action_delay_range
        ws = getattr(self.cfg, "action_delay_warm_start_range", None)
        if ws is None or not self.cfg.training:
            return int(target[0]), int(target[1])
        return ramped_delay_range(ws, target, self.action_accel_scale)

    def symmetry_spec(self, agent: str):
        """Return (LegsMirrorSpec, loss_scale) for agent when left-right mirror symmetry is active, else None."""
        scale = float(getattr(self.cfg, "legs_symmetry_loss_scale", 0.0) or 0.0)
        if agent != "legs" or scale <= 0.0:
            return None
        spec = getattr(self, "_legs_mirror_spec", None)
        if spec is None:
            term_names = self.observation_manager.active_terms["legs"]
            spec = LegsMirrorSpec(term_names, device=self.device)
            self._legs_mirror_spec = spec
            print(f"[INFO] Legs mirror symmetry loss enabled: weight {scale:g}, obs terms {term_names}")
        return spec, scale

    @property
    def action_accel_scale(self) -> float:
        """The share of its weight that the legs' action_accel penalty pays now (mdp.action_term_accel_l2):
        cfg.action_accel_warm_start_scale through the warm start (_update_warm_start), then linearly to 1 over
        cfg.action_accel_ramp_steps env steps; 1 outside training and after a resume past the ramp's start."""
        floor = float(getattr(self.cfg, "action_accel_warm_start_scale", 0.0))
        at = self._accel_started_at
        if at is None:
            return floor
        ramp = self.cfg.action_accel_ramp_steps
        frac = 1.0 if ramp <= 0 else min(1.0, max(0.0, (self.common_step_counter - at) / ramp))
        return floor + (1.0 - floor) * frac

    def save_state(self):
        """Save the curriculum state (the velocity command's kernel stages, whether the arm goals and the action_accel
        ramp have started) to <log_dir>/curriculum/state_<step>.pt and state_latest.pt: a resumed or evaluated run
        starts from it (cfg.state_checkpoint_path)."""
        env_state = {
            "base_velocity": self.command_manager.get_term("base_velocity").state_dict(),
            "arm_goals_enabled": self._arm_command.goals_enabled,
            "action_accel_started": self._accel_started_at is not None,
            "arm_targets": self._arm_command.state_dict(),
        }
        if self.cfg.pelvis_pushes:
            env_state["pelvis_push"] = self.event_manager.get_term_cfg("pelvis_push").func.state_dict()
        directory = os.path.join(self.cfg.log_dir, "curriculum")
        os.makedirs(directory, exist_ok=True)
        for name in (f"state_{self.common_step_counter}.pt", "state_latest.pt"):
            torch.save({"env_state": env_state}, os.path.join(directory, name))

    def _load_state(self, state: dict):
        """The kernel stages, the end of the warm start and the goal curriculum's level saved by save_state."""
        self.command_manager.get_term("base_velocity").load_state_dict(state["base_velocity"])
        self._arm_command.goals_enabled |= state["arm_goals_enabled"]
        self._arm_command.load_state_dict(state.get("arm_targets") or {})
        if self.cfg.pelvis_pushes:
            self.event_manager.get_term_cfg("pelvis_push").func.load_state_dict(state.get("pelvis_push") or {})
        if state.get("action_accel_started"):  # a resumed run restarts its step count: the full weight at once
            self._accel_started_at = -max(self.cfg.action_accel_ramp_steps, 0)
        print(
            f"[INFO] Restored curriculum: arm goals {self._arm_command.goals_enabled}, velocity kernel stages lin"
            f" {state['base_velocity']['lin_kernel_stage']} ang {state['base_velocity']['ang_kernel_stage']}"
        )

    """
    Helpers.
    """

    def _refresh_sensors_after_reset(self, env_ids: Sequence[int]):
        """Make the IMU read the reset state, not the robot's last pose before the reset.

        DirectMARLEnv.step resets envs without updating the kinematics, so the IMU would show the previous
        episode's orientation and a lin_acc of (old velocity) / dt in an episode's first observation. Imu.reset
        also zeroes its previous velocity: the first reading is set to the accelerometer at rest, gravity only.

        Only the kinematics: no scene.write_data_to_sim(), whose actuator models would run (a stateful one, the hip
        rolls' series drive, advanced every env's rotors a physics step: the reset ones off what place() set), and
        whose joint commands and wrenches the next step writes anyway.
        """
        refresh_after_reset(self, env_ids)

    def _set_measured_joint_limits(self):
        """The USD's joint position limits replaced by GolemSysID's measured stops (golem_safety.JOINT_STOPS, from
        assets/h1_2_joint_limits.yaml) when cfg.measured_joint_limits, before the soft limits and the managers read
        them: PhysX's limits and the articulation's hard and soft limits (the asset's factor; _set_soft_joint_limits
        then applies the per-joint ones). The grippers keep the USD's."""
        if not self.cfg.measured_joint_limits:
            print("[INFO] Joint limits: the USD's (measured_joint_limits off)")
            return
        robot = self.scene["robot"]
        names = list(JOINT_STOPS)
        ids = robot.find_joints(names, preserve_order=True)[0]
        limits = torch.tensor([JOINT_STOPS[n] for n in names], device=self.device).unsqueeze(0).repeat(self.num_envs, 1, 1)
        old = lab_data(robot).joint_pos_limits[0, ids].tolist()
        robot.write_joint_position_limit_to_sim(limits, joint_ids=ids)
        moved = {n: [round(v, 4) for v in JOINT_STOPS[n]] for n, o in zip(names, old)
                 if max(abs(o[0] - JOINT_STOPS[n][0]), abs(o[1] - JOINT_STOPS[n][1])) > 1e-4}
        print(f"[INFO] Joint limits: GolemSysID's measured stops ({len(names)} joints, {len(moved)} moved from the USD):"
              f" {moved}")

    def _set_soft_joint_limits(self):
        """Soft limits at cfg.soft_joint_pos_limit_factors of the hard range for the joints it names (Articulation's
        formula, which applies the asset's single factor to every joint). Before the managers: the arm goals
        and joint_pos_limits read them."""
        robot = self.scene["robot"]
        for pattern, factor in self.cfg.soft_joint_pos_limit_factors.items():
            ids, names = robot.find_joints(pattern)
            hard = lab_data(robot).joint_pos_limits[:, ids]
            mean, half_range = hard.mean(dim=-1), 0.5 * (hard[..., 1] - hard[..., 0])
            lab_data(robot).soft_joint_pos_limits[:, ids, 0] = mean - factor * half_range
            lab_data(robot).soft_joint_pos_limits[:, ids, 1] = mean + factor * half_range
            limits = [[round(v, 3) for v in pair] for pair in lab_data(robot).soft_joint_pos_limits[0, ids].tolist()]
            print(f"[INFO] Soft joint limits at {factor} of the hard range: {dict(zip(names, limits))}")
