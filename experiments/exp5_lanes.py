"""
exp5_lanes.py -- Kartiokello as a memory: two lanes in one channel.

Each channel carries a path z(v) in H^2 (an ellipse that changes along the
channel).  Any such path is fixed (up to an isometry) by two functions:

    speed   sigma(v) = |dz/dv|_H      how fast the ellipse changes
    turning kappa(v)                  geodesic curvature: which way it bends

The clock depends only on sigma:  Xi(v) = 1/4 int s sigma(s)^2 ds.
So a reader that only times arrivals (at several cuts v_r) sees the speed
lane and is blind to the turning lane, while a deadline taxes only speed.

  1. Paths with the same sigma and different kappa give identical clocks.
  2. Memory test: store M messages, each = (speed word, turning word).
     - clock reader (arrival times at R cuts): decodes speed word, turning
       word at chance
     - shape reader (sees the ellipses): decodes both
  3. Cost: the deadline is spent entirely by the speed lane.
"""
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kartiokello import cone  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
rng = np.random.default_rng(5)
eps = 0.1
v = cone.vgrid(eps, 1501)
dv = v[1] - v[0]


def path_from(sigma, kappa):
    """Integrate a curve in H^2 (metric dz1^2 + e^{2 z1} dz2^2) with given
    speed sigma(v) and geodesic curvature kappa(v), starting at (0,0) with
    tangent along z1."""
    z = np.zeros((v.size, 2))
    t = np.array([1.0, 0.0])
    for i in range(v.size - 1):
        x = z[i, 0]
        n = np.array([-np.exp(x) * t[1], np.exp(-x) * t[0]])
        dt = np.array([np.exp(2 * x) * t[1] ** 2, -2 * t[0] * t[1]]) * sigma[i] + sigma[i] * kappa[i] * n
        z[i + 1] = z[i] + sigma[i] * t * dv
        t = t + dt * dv
        x = z[i + 1, 0]
        t /= np.sqrt(t[0] ** 2 + np.exp(2 * x) * t[1] ** 2)
    return z[:, 0], z[:, 1]


def bumps(word, centers, width=0.05):
    out = np.zeros_like(v)
    for bit, c in zip(word, centers):
        out += bit * np.exp(-((v - c) / width) ** 2)
    return out


NB = 6
centers = np.linspace(0.2, 0.9, NB)
cuts = np.linspace(0.15, 1.0, 12)


def write(speed_word, turn_word):
    sigma = 0.3 + 1.2 * bumps(speed_word, centers)
    kappa = 3.0 * bumps(2 * np.array(turn_word) - 1, centers)
    return path_from(sigma, kappa)


def clock_read(z1, z2):
    _, u, _ = cone.clock(v, z1, z2)
    return np.interp(cuts, v, u)


def shape_read(z1, z2):
    idx = np.searchsorted(v, cuts) - 1
    return np.concatenate([z1[idx], z2[idx]])


# ---- 1. same speed, different turning ------------------------------------------
sigma = 0.3 + 1.2 * bumps([1, 0, 1, 1, 0, 1], centers)
clocks = []
paths = []
for kap_scale in [0.0, 2.0, -4.0, 6.0]:
    kappa = kap_scale * np.sin(7 * v)
    z1, z2 = path_from(sigma, kappa)
    paths.append((z1, z2, kap_scale))
    clocks.append(cone.clock(v, z1, z2)[0])
spread = (max(clocks) - min(clocks)) / np.mean(clocks)
print("1. clocks for four turnings at one speed profile:", np.round(clocks, 6), " rel spread", spread)

# ---- 2. memory test -----------------------------------------------------------
# Template banks: every 6-bit speed word, every 6-bit turning word.
import itertools
words = np.array(list(itertools.product([0, 1], repeat=NB)))
print("   building template banks ...")
clock_bank = np.array([clock_read(*write(w, np.zeros(NB, int))) for w in words])
shape_bank = {}
for sw in words:
    for tw in words:
        shape_bank[(tuple(sw), tuple(tw))] = None  # filled lazily below

CLOCK_NOISE, JITTER = 5e-4, 0.10
trials = 200
bits = dict(clock_speed=[], clock_turn=[], shape_speed=[], shape_turn=[])
for _ in range(trials):
    sw = words[rng.integers(64)]
    tw = words[rng.integers(64)]
    z1, z2 = write(sw * rng.uniform(1 - JITTER, 1 + JITTER, NB), tw)
    # clock reader: speed word from the bank
    probe = clock_read(z1, z2) + rng.normal(0, CLOCK_NOISE, cuts.size)
    js = np.argmin(np.sum((clock_bank - probe) ** 2, axis=1))
    bits["clock_speed"].append(np.mean(words[js] == sw))
    # clock reader asked for the turning word: even knowing the speed word,
    # all 64 turnings give the same clock -> its best guess is a coin flip
    cands = np.array([clock_read(*write(sw, t)) for t in words[rng.choice(64, 8, replace=False)]])
    spread_t = np.ptp(cands, axis=0).max()
    guess = words[rng.integers(64)] if spread_t < CLOCK_NOISE else None
    bits["clock_turn"].append(np.mean(guess == tw) if guess is not None else np.nan)
    # shape reader: sees z at the cuts; decode speed from speed+turn banks
    sp = shape_read(z1, z2) + rng.normal(0, 1e-2, 2 * cuts.size)
    best, bestd = None, np.inf
    for t2 in words:  # search turning words at the decoded-by-clock speed and the true one
        for s2 in (words[js], sw):
            key = (tuple(s2), tuple(t2))
            if shape_bank[key] is None:
                shape_bank[key] = shape_read(*write(s2, t2))
            dd = np.sum((shape_bank[key] - sp) ** 2)
            if dd < bestd:
                best, bestd = key, dd
    bits["shape_speed"].append(np.mean(np.array(best[0]) == sw))
    bits["shape_turn"].append(np.mean(np.array(best[1]) == tw))
acc = {k: float(np.nanmean(val)) for k, val in bits.items()}
print("2. per-bit accuracy:", acc, "  (0.5 = coin flip)")

# ---- 3. cost -------------------------------------------------------------------
# For random speed words: how much does the clock move across turning words,
# versus how much it moves per speed bit?
spreads, cost = [], []
for _ in range(30):
    sw = rng.integers(0, 2, NB)
    cl = [cone.clock(v, *write(sw, words[j]))[0] for j in rng.choice(64, 8, replace=False)]
    spreads.append(np.ptp(cl))
    cost.append((sw.sum(), np.mean(cl)))
cost = np.array(cost)
slope_speed = float(np.polyfit(cost[:, 0], cost[:, 1], 1)[0])
slope_turn = float(np.max(spreads))
print(f"3. clock delay per speed bit = {slope_speed:.5f};  largest clock change from"
      f" re-writing the turning lane = {slope_turn:.2e}")

# ---- plot ----------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for (z1, z2, ks), col in zip(paths, ["#2a6f97", "#c44536", "#6a994e", "#bc6c25"]):
    # draw in the upper half plane: x = z2, y = e^{-z1}
    ax[0].plot(z2, np.exp(-z1), "-", color=col, label=f"turning ×{ks:g}")
ax[0].set_xlabel("x  (shear)")
ax[0].set_ylabel("y = e^{-z1}  (stretch)")
ax[0].set_title(f"1. one speed profile, four turnings\nclocks equal to {spread:.1e}")
ax[0].legend(fontsize=8)
ax[0].set_aspect("equal", adjustable="datalim")

labels = ["clock reader\nspeed lane", "clock reader\nturning lane", "shape reader\nspeed lane", "shape reader\nturning lane"]
vals = [acc["clock_speed"], acc["clock_turn"], acc["shape_speed"], acc["shape_turn"]]
ax[1].bar(range(4), vals, color=["#2a6f97", "#c44536", "#2a6f97", "#c44536"])
ax[1].axhline(0.5, color="#999", ls="--", lw=1)
ax[1].set_xticks(range(4), labels, fontsize=8)
ax[1].set_ylim(0, 1.05)
ax[1].set_ylabel("per-bit accuracy (0.5 = coin flip)")
ax[1].set_title("2. noisy writes, two readers")

ax[2].plot(cost[:, 0] + rng.uniform(-0.12, 0.12, len(cost)), cost[:, 1], "o", ms=5, color="#2a6f97",
           label=f"speed lane: {slope_speed:.4f} per bit")
ax[2].errorbar(cost[:, 0] + 0.25, cost[:, 1], yerr=np.array(spreads) / 2, fmt="none", ecolor="#c44536",
               capsize=2, label=f"turning lane: ≤ {slope_turn:.0e} total")
ax[2].set_xlabel("number of 1-bits in the speed word")
ax[2].set_ylabel("corner clock u*")
ax[2].set_title("3. only the speed lane spends the deadline")
ax[2].legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "exp5_lanes.png"), dpi=130)
with open(os.path.join(OUT, "exp5_lanes.json"), "w") as fh:
    json.dump(dict(clock_spread_same_speed=spread, per_bit_accuracy=acc,
                   clock_noise=CLOCK_NOISE, write_jitter=JITTER,
                   delay_per_speed_bit=slope_speed, turning_lane_max_clock_change=slope_turn), fh, indent=1)
