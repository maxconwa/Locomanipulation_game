"""A robot that is carried on when it stops: a hidden horizontal force on the pelvis, for training (locomanipulation_mjx/waypoint.py)
and the tests (evals/common/target_walk.py). The law and the legs' policy are not told. One file for both, plain functions of arrays;
`xp` is the array module.

In a part of the episodes every stop of the law starts one push: it sets in around the stop, swells and fades as a sin^2 and goes
mostly forward, whatever the last walk was (the real robot's stops: 14 cm forward, after walking back too)."""
import numpy as np

# base, per_s: the peak, a share of the robot's weight, that carries agent_79152 14 cm in MuJoCo: base + per_s / seconds (25 Dec 2026: .5 to 1.5 s,
# after walking forward, back and left). The stance takes up anything under about .9 of it without a step; 1.12 of it make 20 cm. So the sizes, shares of that peak:
# mean 1, episode and stop the standard deviations between episodes and between the stops of one, most the upper limit. episodes: the share that have it. delay: s after the law first asks for no
# speed (its command then still runs down for up to .7 s). forward: the share that goes along +x; the others go left, right or back, with
# aside and back of the peak, for there it takes less. No slanting pushes: at 45 degrees and .13 of the weight agent_79152 often walks on by itself, up to 1.7 m.
CARRY = dict(base=0.092, per_s=0.054, episodes=0.6, mean=1.0, episode=0.06, stop=0.03, most=1.12, delay=(0.0, 0.4), seconds=(0.5, 1.5), forward=0.8, aside=0.89, back=0.72)


def episode(c, u, z, xp=np):
    """(N,) the size this episode's pushes lie around, 0: none. u, z (N,): uniform on 0..1, normal."""
    return xp.where(u < c["episodes"], xp.clip(c["mean"] + c["episode"] * z, 0.0, c["most"]), 0.0)


def none(n, xp=np):
    return {"t": xp.full(n, 1e9), "seconds": xp.ones(n), "peak": xp.zeros((n, 2))}


def step(c, s, stop, around, u, z, dt, xp=np):
    """One policy step. stop (N,) bool: the law asks for no speed from now on, and did before. around: episode()'s. u (N, 4)
    uniform, z (N,) normal, used where a push starts; one under way goes on to its end."""
    t = s["t"] + dt
    start = stop & (around > 0.0) & (t >= s["seconds"])
    span = lambda r, x: r[0] + (r[1] - r[0]) * x  # noqa: E731
    ahead, back, left = u[:, 2] < c["forward"], u[:, 3] < 1.0 / 3.0, u[:, 3] < 2.0 / 3.0
    x = xp.where(ahead, 1.0, xp.where(back, -c["back"], 0.0))
    y = xp.where(ahead | back, 0.0, xp.where(left, c["aside"], -c["aside"]))
    seconds = span(c["seconds"], u[:, 1])
    size = xp.clip(around + c["stop"] * z, 0.0, c["most"]) * (c["base"] + c["per_s"] / seconds)
    peak = size[:, None] * xp.stack([x, y], 1)
    return {"t": xp.where(start, -span(c["delay"], u[:, 0]), t), "seconds": xp.where(start, seconds, s["seconds"]),
            "peak": xp.where(start[:, None], peak, s["peak"])}


def largest(c):
    """The highest peak there is, a share of the weight."""
    return c["most"] * (c["base"] + c["per_s"] / c["seconds"][0])


def force(s, xp=np):
    """(N, 2) forward and left in the stance frame, as a share of the robot's weight."""
    on = (s["t"] > 0.0) & (s["t"] < s["seconds"])
    return s["peak"] * (on * xp.sin(np.pi * xp.clip(s["t"] / s["seconds"], 0.0, 1.0)) ** 2)[:, None]
