"""The learner: main's RewardShareMAPPO (recurrent.py on skrl's MAPPO) in JAX. Per agent an LSTM actor (its cell capped)
into an MLP, a two-head critic on the shared state, running scalers, Adam with a KL-driven rate. What an agent learns
from: its own stream and lambda times the other's tracking stream, each valued by the head that predicts it.

update() keeps skrl's order: every agent's targets first; then per agent the epochs over fixed groups of envs, the scalers
fitted during the first epoch, an epoch cut short once its KL passes the threshold, one rate step per epoch. A frozen
actor gets no gradient and its rate stays."""
import math

import jax
import jax.numpy as jp
import numpy as np

from .shared import task
from .target import MIRROR

AGENTS, OTHER = ("legs", "arms"), {"legs": "arms", "arms": "legs"}
CLIP, EPS = 5.0, 1e-8  # RunningStandardScaler's


# ---------------------------------------------------------------- networks

def linear(key, n_in, n_out):
    """torch's default initialisation."""
    a, b = jax.random.split(key)
    r = 1.0 / math.sqrt(n_in)
    return {"weight": jax.random.uniform(a, (n_out, n_in), minval=-r, maxval=r), "bias": jax.random.uniform(b, (n_out,), minval=-r, maxval=r)}


def mlp(layers, x):
    for i, p in enumerate(layers):
        x = x @ p["weight"].T + p["bias"]
        if i < len(layers) - 1:
            x = jax.nn.elu(x)
    return x


def lstm_step(p, x_gates, h, c, cap):
    """One step, given the inputs' share of the gates (torch's order i, f, g, o). -> output, h, the capped c."""
    i, f, g, o = jp.split(x_gates + h @ p["weight_hh"].T, 4, -1)
    c = jax.nn.sigmoid(f) * c + jax.nn.sigmoid(i) * jp.tanh(g)
    h = jax.nn.sigmoid(o) * jp.tanh(c)
    return h, cap * jp.tanh(c / cap)


def lstm_gates(p, x):
    return x @ p["weight_ih"].T + p["bias_ih"] + p["bias_hh"]


# ---------------------------------------------------------------- scalers

def scaler(n):
    return {"mean": jp.zeros(n), "var": jp.ones(n), "count": jp.ones(())}


def scale(s, x):
    return jp.clip((x - s["mean"]) / (jp.sqrt(s["var"]) + EPS), -CLIP, CLIP)


def fit(s, x):
    x = x.reshape(-1, x.shape[-1])
    n, total = x.shape[0], s["count"] + x.shape[0]
    delta = x.mean(0) - s["mean"]
    m2 = s["var"] * s["count"] + x.var(0, ddof=1) * n + jp.square(delta) * s["count"] * n / total
    return {"mean": s["mean"] + delta * n / total, "var": m2 / total, "count": total}


# ---------------------------------------------------------------- targets

def gae(rewards, values, last, terminated, truncated, gamma, lam, bootstrap):
    """skrl's compute_gae on (T, N): returns, normalized advantages."""
    going = 1.0 - (jp.maximum(terminated, truncated) if bootstrap else terminated)
    following = jp.concatenate([values[1:], last[None]])

    def back(adv, x):
        r, v, nv, g = x
        adv = r - v + gamma * g * (nv + lam * adv)
        return adv, adv
    _, adv = jax.lax.scan(back, jp.zeros_like(last), (rewards, values, following, going), reverse=True)
    return adv + values, (adv - adv.mean()) / (adv.std(ddof=1) + 1e-8)


class Learner:
    def __init__(self, cfg: dict, sizes: dict[str, int], actions: dict[str, int], num_envs: int):
        """cfg: config.load()'s; sizes: legs, arms, critic observation sizes; actions: legs, arms."""
        a = cfg["agent"]
        self.c, self.sizes, self.actions, self.n = a["agent"], sizes, actions, num_envs
        policy, value = a["models"]["policy"], a["models"]["value"]
        self.layers, self.value_layers = policy["network"][0]["layers"], value["network"][0]["layers"]
        rnn = policy["rnn"]
        assert rnn["num_layers"] == 1 and rnn["skip_observations"] and rnn["cell_cap"] > 0 and not policy["clip_actions"]
        assert sorted(a["no_value_preprocessor"]) == ["arms", "legs"] and self.c["rewards_shaper_scale"] == 1.0
        assert not cfg["warm_start_policy_action_dims"] and self.c["learning_rate_scheduler"] == "KLAdaptiveLR"
        self.hidden, self.cap = rnn["hidden_size"], rnn["cell_cap"]
        self.bounds = {**a["log_std_bounds"], **cfg["policy_log_std_bounds"]}
        self.std_clamp = (min(b[0] for b in self.bounds.values()), max(b[1] for b in self.bounds.values()))
        self.init_std, self.init_scale = cfg["policy_initial_std"], cfg["policy_output_init_scale"]
        self.initial_log_std, self.frozen_first = policy["initial_log_std"], cfg["warm_start_frozen_policies"]
        names = [k for k, v in cfg["observations"]["legs"].items() if isinstance(v, dict)]
        last = {"target_odometry": [1.0, -1.0, -1.0], "target": MIRROR}.get(names[-1], [])  # short_moves.py's x, y, yaw; target.py's: main's mirror doesn't know them
        spec = [list(x) for x in task("symmetry").build_legs_mirror(names[:-1] if last else names)]
        spec[0] += [len(spec[0]) + i for i in range(len(last))]
        spec[1] += last
        self.mirror, self.sym_weight = [np.array(x) for x in spec], cfg["legs_symmetry_loss_scale"]
        self.sym_memory = cfg.get("steady", {}).get("sym_memory", False)  # steady.py: the left-right loss with the memories the episode built up
        self.sym_moving = cfg.get("steady", {}).get("sym_moving", False)  # and only while a velocity is asked for
        assert not self.sym_moving or names[:3] == ["base_ang_vel", "projected_gravity", "velocity_commands"]  # raw[..., 6:9]
        self.start = cfg.get("waypoint")  # waypoint.py: the arms' actor and all scalers stay, the critics have a rate of their own
        self.length, self.batches = self.c["rollouts"], self.c["mini_batches"]
        assert num_envs % self.batches == 0

    def of(self, name, agent):
        v = self.c[name]
        return v[agent] if isinstance(v, dict) else v

    # ------------------------------------------------------------ state

    def init(self, key) -> dict:
        out, number = {}, jp.result_type(float)  # typed outright: a weakly typed start would compile the train step twice
        for k, a in zip(jax.random.split(key, 2), AGENTS):
            ks, n, h = iter(jax.random.split(k, 16)), self.sizes[a], self.hidden
            u = lambda *s: jax.random.uniform(next(ks), s, minval=-1 / math.sqrt(h), maxval=1 / math.sqrt(h))  # noqa: E731
            wide = [h + n, *self.layers, self.actions[a]]
            net = [linear(next(ks), i, o) for i, o in zip(wide[:-1], wide[1:])]
            if a in self.init_scale:
                net[-1] = {"weight": net[-1]["weight"] * self.init_scale[a], "bias": jp.zeros_like(net[-1]["bias"])}
            start = math.log(self.init_std[a]) if a in self.init_std else self.initial_log_std
            policy = {"lstm": {"weight_ih": u(4 * h, n), "weight_hh": u(4 * h, h), "bias_ih": u(4 * h), "bias_hh": u(4 * h)}, "net": net,
                      "log_std": jp.clip(jp.full(self.actions[a], start, number), *self.bounds[a])}
            wide = [self.sizes["critic"], *self.value_layers, 2]
            params = {"policy": policy, "value": [linear(next(ks), i, o) for i, o in zip(wide[:-1], wide[1:])]}
            zeros = lambda: jax.tree.map(jp.zeros_like, params)  # noqa: E731
            out[a] = {"params": params, "m": zeros(), "v": zeros(), "t": {"policy": jp.zeros(()), "value": jp.zeros(())},
                      "lr": jp.asarray(self.c["learning_rate"], number), "obs": scaler(n), "state": scaler(self.sizes["critic"])}
        return out

    def memory(self):
        """The actors' LSTM states."""
        return {a: (jp.zeros((self.n, self.hidden)), jp.zeros((self.n, self.hidden))) for a in (*AGENTS, *(["mirror"] if self.sym_memory else []))}

    def flip(self, raw):
        """The legs' raw observations of the mirrored robot."""
        return raw[..., self.mirror[0]] * self.mirror[1]

    # ------------------------------------------------------------ the models

    def log_std(self, policy):
        return jp.clip(policy["log_std"], *self.std_clamp)

    def log_prob(self, mean, log_std, x):
        return (-0.5 * jp.square((x - mean) / jp.exp(log_std)) - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)

    def actor(self, policy, x, memory):
        """One step on scaled observations. -> mean, the new memory."""
        h, c = lstm_step(policy["lstm"], lstm_gates(policy["lstm"], x), *memory, self.cap)
        return mlp(policy["net"], jp.concatenate([h, x], -1)), (h, c)

    def actor_sequence(self, policy, x, memory, keep):
        """x (T, B, ·) scaled, keep (T, B): 0 where an episode ended with the step. -> means (T, B, ·)."""
        def step(m, xs):
            g, k = xs
            h, c = lstm_step(policy["lstm"], g, *m, self.cap)
            return (h * k[:, None], c * k[:, None]), h
        _, h = jax.lax.scan(step, memory, (lstm_gates(policy["lstm"], x), keep))
        return mlp(policy["net"], jp.concatenate([h, x], -1))

    def act(self, s, obs, memory, key=None):
        """Every agent's step: actions (N, 27; legs, arms), their means, log-probabilities, both critic heads, memories.
        key None: the means."""
        out = {"action": [], "mean": [], "log_prob": {}, "value": {}}
        new = {}
        for i, a in enumerate(AGENTS):
            p = s[a]["params"]
            mean, new[a] = self.actor(p["policy"], scale(s[a]["obs"], obs[a]), memory[a])
            std = self.log_std(p["policy"])
            x = mean if key is None else mean + jp.exp(std) * jax.random.normal(jax.random.fold_in(key, i), mean.shape, mean.dtype)
            out["action"].append(x)
            out["mean"].append(mean)
            out["log_prob"][a] = self.log_prob(mean, std, x)
            out["value"][a] = self.value(s, a, obs["critic"])
        if self.sym_memory:  # what the legs would remember had all of it happened to the mirrored robot
            p = s["legs"]["params"]["policy"]["lstm"]
            new["mirror"] = lstm_step(p, lstm_gates(p, scale(s["legs"]["obs"], self.flip(obs["legs"]))), *memory["mirror"], self.cap)
        return {**out, "action": jp.concatenate(out["action"], 1), "mean": jp.concatenate(out["mean"], 1)}, new

    def value(self, s, agent, states):
        return mlp(s[agent]["params"]["value"], scale(s[agent]["state"], states))

    # ------------------------------------------------------------ rollout records and targets

    def streams(self, s, out, next_states):
        """One env step's reward streams per agent: own, track, cross (reward_share_streams), each bootstrapped at a
        time-out under the agent's own flag with the head that predicts it. out: Env.step's."""
        nxt = {a: self.value(s, a, next_states) for a in AGENTS}
        res = {}
        for a in AGENTS:
            boot = self.of("discount_factor", a) * out["timeout"] * self.of("time_limit_bootstrap", a)
            res[a] = {"own": out["own"][a] + boot * nxt[a][:, 0], "track": out["track"][a] + boot * nxt[a][:, 1],
                      "cross": out["lambda"][a] * (out["track"][OTHER[a]] + boot * nxt[OTHER[a]][:, 1])}
        return res

    def targets(self, s, roll, last_states, last_lambda):
        """reward_share_targets: per agent both heads' returns (T, N, 2) and the advantages (T, N)."""
        last, v, out = {a: self.value(s, a, last_states) for a in AGENTS}, roll["value"], {}
        for a in AGENTS:
            j, st = OTHER[a], roll["streams"][a]
            kw = (roll["terminated"], roll["truncated"], self.of("discount_factor", a), self.of("gae_lambda", a), self.of("time_limit_bootstrap", a))
            own, _ = gae(st["own"], v[a][..., 0], last[a][:, 0], *kw)
            track, _ = gae(st["track"], v[a][..., 1], last[a][:, 1], *kw)
            _, adv = gae(st["own"] + st["cross"], v[a][..., 0] + roll["lambda"][a] * v[j][..., 1], last[a][:, 0] + last_lambda[a] * last[j][:, 1], *kw)
            out[a] = (jp.stack([own, track], -1), adv)
        return out

    # ------------------------------------------------------------ the update

    def _symmetry(self, policy, obs_scaler, raw, x, keep, memories=None):
        """memories: the legs' and the mirrored legs' at the first step; None: both empty, as in main."""
        _, _, act_perm, act_sign = self.mirror
        flipped = scale(obs_scaler, self.flip(raw))
        zero = jp.zeros((2 * x.shape[1], self.hidden), x.dtype)
        begin = jax.tree.map(lambda a, b: jp.concatenate([a, b]), *memories) if memories else (zero, zero)
        mean = self.actor_sequence(policy, jp.concatenate([x, flipped], 1), begin, jp.concatenate([keep, keep], 1))
        here, there = jp.split(mean, 2, 1)
        std = policy["log_std"]
        off = jp.square(there - here[..., act_perm] * act_sign)
        if self.sym_moving:
            off = off * (jp.abs(raw[..., 6:9]).max(-1, keepdims=True) > 0.02)
        return self.sym_weight * (off.mean() + 0.5 * jp.square(std - std[act_perm]).mean())

    def _loss(self, params, agent, x, states, b, frozen, obs_scaler):
        """The total loss, and (KL, parts). x, states: scaled, (T, B, ·)."""
        policy, keep = params["policy"], 1.0 - jp.maximum(b["terminated"], b["truncated"])
        std = self.log_std(policy)
        logp = self.log_prob(self.actor_sequence(policy, x, b["memory"], keep), std, b["action"])
        diff = logp - b["log_prob"]
        ratio, clip = jp.exp(diff), self.of("ratio_clip", agent)
        kl = (ratio - 1.0 - diff).mean()
        surrogate = -jp.minimum(b["advantage"] * ratio, b["advantage"] * jp.clip(ratio, 1 - clip, 1 + clip)).mean()
        entropy = -self.of("entropy_loss_scale", agent) * (0.5 + 0.5 * math.log(2 * math.pi) + std).sum()
        sym = self._symmetry(policy, obs_scaler, b["obs"], x, keep, (b["memory"], b["mirror"]) if self.sym_memory else None) if agent == "legs" and self.sym_weight > 0 else 0.0
        v, vc = mlp(params["value"], states), self.of("value_clip", agent)
        v = b["value"] + jp.clip(v - b["value"], -vc, vc)
        heads = jp.square(b["returns"] - v).mean((0, 1))
        value = self.of("value_loss_scale", agent) * heads.sum()
        actor = surrogate + entropy + sym
        return jp.where(frozen, 0.0, actor) + value, (jax.lax.stop_gradient(kl), {"policy": surrogate, "entropy": entropy, "symmetry": sym, "value": value, "head_own": heads[0], "head_track": heads[1]})

    def _adam(self, s, grads, frozen):
        """clip_grad_norm_ over the actor and the critic together, then torch's Adam; a frozen actor is not touched."""
        rate = {"policy": s["lr"], "value": self.start["critic_lr"] if self.start else s["lr"]}
        g = {"policy": jax.tree.map(lambda x: jp.where(frozen, 0.0, x), grads["policy"]), "value": grads["value"]}
        norm = jp.sqrt(sum(jp.square(x).sum() for x in jax.tree.leaves(g)))
        shrink = jp.minimum(self.c["grad_norm_clip"] / (norm + 1e-6), 1.0)
        new = {"params": {}, "m": {}, "v": {}, "t": {}}
        for part in ("policy", "value"):
            skip = frozen & (part == "policy")
            t = s["t"][part] + 1.0
            m = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g * shrink, s["m"][part], g[part])
            v = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * jp.square(g * shrink), s["v"][part], g[part])
            p = jax.tree.map(lambda p, m, v: p - rate[part] * (m / (1 - 0.9**t)) / (jp.sqrt(v / (1 - 0.999**t)) + 1e-8), s["params"][part], m, v)
            for k, x, old in (("params", p, s["params"][part]), ("m", m, s["m"][part]), ("v", v, s["v"][part]), ("t", t, s["t"][part])):
                new[k][part] = jax.tree.map(lambda a, b: jp.where(skip, b, a), x, old)
        return {**s, **new}, norm

    def _update_agent(self, agent, s, data, frozen):
        """data: the agent's rollout, (T, N, ·)."""
        size, stop_at = self.n // self.batches, self.of("kl_threshold", agent)
        rate = self.of("learning_rate_scheduler_kwargs", agent)
        cut = lambda x, axis: jp.moveaxis(x.reshape(*x.shape[:axis], self.batches, size, *x.shape[axis + 1:]), axis, 0)  # noqa: E731
        groups = {k: jax.tree.map(lambda x: cut(x, 0 if k in ("memory", "mirror") else 1), v) for k, v in data.items()}

        def batch(carry, b):
            s, stopped, first = carry
            train = first & ~stopped if not self.start else jp.zeros((), bool)
            pick = lambda new, old: jax.tree.map(lambda a, b: jp.where(train, a, b), new, old)  # noqa: E731
            s = {**s, "obs": pick(fit(s["obs"], b["obs"]), s["obs"]), "state": pick(fit(s["state"], b["state"]), s["state"])}
            x, states = scale(s["obs"], b["obs"]), scale(s["state"], b["state"])
            (_, (kl, parts)), grads = jax.value_and_grad(self._loss, has_aux=True)(s["params"], agent, x, states, b, frozen, s["obs"])
            counted = ~stopped
            stopped = stopped | ((stop_at > 0) & (kl > stop_at))
            moved, norm = self._adam(s, grads, frozen)
            s = jax.tree.map(lambda a, b: jp.where(stopped, b, a), moved, s)
            parts = {k: jp.where(stopped, 0.0, v) for k, v in {**parts, "grad_norm": norm}.items()}
            return (s, stopped, first), (kl, counted, {**parts, "steps": 1.0 - stopped})

        def epoch(s, i):
            (s, _, _), (kl, counted, parts) = jax.lax.scan(batch, (s, jp.zeros((), bool), i == 0), groups)
            kl = (kl * counted).sum() / counted.sum()
            lr = jp.where(kl > 2.0 * rate["kl_threshold"], jp.maximum(s["lr"] / 1.5, rate["min_lr"]),
                          jp.where(kl < rate["kl_threshold"] / 2.0, jp.minimum(s["lr"] * 1.5, rate["max_lr"]), s["lr"]))
            return {**s, "lr": jp.where(frozen, s["lr"], lr)}, (kl, parts)
        s, (kl, parts) = jax.lax.scan(epoch, s, jp.arange(self.c["learning_epochs"]))
        policy = s["params"]["policy"]
        s["params"] = {**s["params"], "policy": {**policy, "log_std": jp.clip(policy["log_std"], *self.bounds[agent])}}
        total = self.c["learning_epochs"] * self.batches
        log = {k: v.sum() / total for k, v in parts.items()}
        return s, {**log, "kl": kl.mean(), "lr": s["lr"], "std": jp.exp(self.log_std(s["params"]["policy"])).mean()}

    def update(self, s, roll, last_states, last_lambda, warm, hold=None):
        """hold (waypoint.py): only the critics learn. roll: obs {legs, arms, critic}, action {a}, log_prob {a}, value {a: (T, N, 2)}, streams, lambda, terminated,
        truncated, memory {a: (h, c) at its first step}. warm: the warm start is on (its frozen actors stay)."""
        goals, out, logs = self.targets(s, roll, last_states, last_lambda), {}, {}
        for a in AGENTS:
            returns, advantage = goals[a]
            data = {"obs": roll["obs"][a], "state": roll["obs"]["critic"], "action": roll["action"][a], "log_prob": roll["log_prob"][a],
                    "value": roll["value"][a], "returns": returns, "advantage": advantage, "terminated": roll["terminated"],
                    "truncated": roll["truncated"], "memory": roll["memory"][a]}
            if a == "legs" and self.sym_memory:
                data["mirror"] = roll["memory"]["mirror"]
            frozen = jp.asarray(warm) & (a in self.frozen_first)
            if self.start:
                frozen = jp.ones((), bool) if a == "arms" else jp.asarray(hold)
            out[a], logs[a] = self._update_agent(a, s[a], data, frozen)
        return out, logs


# ---------------------------------------------------------------- main's checkpoint format

def to_torch(s, cap):
    """agent_<step>.pt as skrl writes it for main's agent, without the optimizer: what play, the export and the evals load."""
    import torch
    t = lambda x, d=torch.float32: torch.tensor(np.asarray(x), dtype=d)  # noqa: E731
    out = {}
    for a in AGENTS:
        p, v = s[a]["params"]["policy"], s[a]["params"]["value"]
        policy = {"log_std_parameter": t(p["log_std"]), "cell_cap_value": torch.tensor([float(cap)])}
        policy.update({f"lstm.{k}_l0": t(x) for k, x in p["lstm"].items()})
        policy.update({f"net.{2 * i}.{k}": t(x) for i, layer in enumerate(p["net"]) for k, x in layer.items()})
        d = torch.float64
        out[a] = {"policy": policy, "value": {f"net.{2 * i}.{k}": t(x) for i, layer in enumerate(v) for k, x in layer.items()}}
        for name, key in (("observation_preprocessor", "obs"), ("state_preprocessor", "state")):
            out[a][name] = {"running_mean": t(s[a][key]["mean"], d), "running_variance": t(s[a][key]["var"], d), "current_count": t(s[a][key]["count"], d)}
    return out


def from_torch(s, modules):
    """The reverse: a checkpoint's networks and scalers into the learner's state s (fresh optimizers)."""
    x = lambda v: jp.asarray(np.asarray(v.detach().cpu()), jp.result_type(float))  # noqa: E731
    out = {}
    for a in AGENTS:
        m, p = modules[a], s[a]["params"]["policy"]
        layers = lambda d, n: [{k: x(d[f"net.{2 * i}.{k}"]) for k in ("weight", "bias")} for i in range(n)]  # noqa: E731
        params = {"policy": {"lstm": {k: x(m["policy"][f"lstm.{k}_l0"]) for k in p["lstm"]}, "net": layers(m["policy"], len(p["net"])),
                             "log_std": x(m["policy"]["log_std_parameter"])}, "value": layers(m["value"], len(s[a]["params"]["value"]))}
        get = lambda d: {"mean": x(d["running_mean"]), "var": x(d["running_variance"]), "count": x(d["current_count"])}  # noqa: E731
        out[a] = {**s[a], "params": params, "obs": get(m["observation_preprocessor"]), "state": get(m["state_preprocessor"])}
    return out


def widen(s, sizes, new):
    """from_torch's state of a run with fewer inputs, for the networks of `sizes`, whose additional inputs come after the old ones.
    Their weights are 0 in the LSTM, in the actor's MLP, which sees [h, x], and in the critics: so the networks do what they did.
    Adam starts afresh. new {"legs", "critic"}: mean and var for the scalers of the additional inputs."""
    def pad(w, k):
        return jp.concatenate([w, jp.zeros((*w.shape[:-1], k), w.dtype)], -1)

    def scaled(old, x, k):
        if not k:
            return old
        if x is None or len(x["mean"]) != k:
            raise ValueError(f"{k} additional inputs, scalers for {0 if x is None else len(x['mean'])}")
        return {**old, **{i: jp.concatenate([old[i], jp.asarray(x[i], old[i].dtype)]) for i in ("mean", "var")}}
    out = {}
    for a in AGENTS:
        k, c = (sizes[g] - len(s[a][x]["mean"]) for g, x in ((a, "obs"), ("critic", "state")))
        if min(k, c) < 0:
            raise ValueError(f"{a}: the checkpoint has more inputs than this run")
        policy, value = s[a]["params"]["policy"], s[a]["params"]["value"]
        first = lambda layers, n: [{**layers[0], "weight": pad(layers[0]["weight"], n)}, *layers[1:]]  # noqa: E731
        params = {"policy": {**policy, "lstm": {**policy["lstm"], "weight_ih": pad(policy["lstm"]["weight_ih"], k)}, "net": first(policy["net"], k)}, "value": first(value, c)}
        zeros = lambda: jax.tree.map(jp.zeros_like, params)  # noqa: E731
        out[a] = {**s[a], "params": params, "m": zeros(), "v": zeros(), "t": jax.tree.map(jp.zeros_like, s[a]["t"]),
                  "obs": scaled(s[a]["obs"], new.get(a), k), "state": scaled(s[a]["state"], new["critic"], c)}
    return out


def adam_of(s):
    """What to_torch leaves out: Adam's moments and counts and the learning rate, as numpy arrays in the learner's own layout."""
    return {a: jax.tree.map(np.asarray, {k: s[a][k] for k in ("m", "v", "t", "lr")}) for a in AGENTS}


def with_adam(s, saved):
    """The reverse: adam_of's into the learner's state s."""
    return {a: {**s[a], **jax.tree.map(lambda x, old: jp.asarray(x, old.dtype), saved[a], {k: s[a][k] for k in saved[a]})} for a in AGENTS}
