"""
exp6_heads.py -- three readers on clock-law rings, with unknown poses.

Each written ring gets a random global SL(2,R) pose (how the ellipse field
happens to sit -- physically arbitrary).  Words: 6 speed bits + 6 turning
bits.  Writes are noisy (speed amplitudes jittered +-10%), readings noisy.

  timing head : 12 segment times                 -> decodes speed word from a bank
  sweep head  : local sigma(v), kappa(v)          -> reads both words directly,
                                                    bit by bit, no bank, no frame
  frame reader: raw (z1, z2) at the taps vs a bank built in the lab frame
                                                 -> fine at pose = identity,
                                                    lost under unknown poses
"""
import itertools
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kartiokello import cone, rings  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
rng = np.random.default_rng(11)
NB = 6
taps = np.linspace(0.15, 1.0, 12)
words = np.array(list(itertools.product([0, 1], repeat=NB)))
TIME_NOISE, SHAPE_NOISE, SMOOTH, JITTER = 5e-4, 5e-4, 40, 0.10

print("building banks ...")
time_bank = np.array([rings.Ring(w, np.zeros(NB, int)).segment_times(taps) for w in words])
# frame bank: all speed x a subset of turning words is enough to show the effect;
# use the full 64 x 64 only at the taps actually decoded
frame_bank = {}


def frame_feat(r):
    idx = np.searchsorted(r.v, taps) - 1
    return np.concatenate([r.z1[idx], r.z2[idx]])


def frame_decode(feat, sw_hint):
    best, bd = None, np.inf
    for s in words[np.argsort(np.sum(np.abs(words - sw_hint), 1))[:4]]:  # near the timing guess
        for t in words:
            key = (tuple(s), tuple(t))
            if key not in frame_bank:
                frame_bank[key] = frame_feat(rings.Ring(s, t))
            d = np.sum((frame_bank[key] - feat) ** 2)
            if d < bd:
                best, bd = key, d
    return np.array(best[0]), np.array(best[1])


rows = []
for posed in [False, True]:
    acc = {k: [] for k in ["timing_speed", "head_speed", "head_turn", "frame_speed", "frame_turn"]}
    for trial in range(120):
        sw = words[rng.integers(64)]
        tw = words[rng.integers(64)]
        pose = cone.random_sl2(rng) if posed else None
        r = rings.Ring(sw, tw, jitter=JITTER, rng=rng, pose=pose)
        # timing head
        probe = r.segment_times(taps) + rng.normal(0, TIME_NOISE, taps.size)
        js = np.argmin(np.sum((time_bank - probe) ** 2, 1))
        acc["timing_speed"].append(np.mean(words[js] == sw))
        # sweep head: read bits straight off the invariants at the bump centres
        sig, kap = rings.sweep_head(r.v, r.z1, r.z2, noise=SHAPE_NOISE, rng=rng, smooth=SMOOTH)
        s_bits = (np.interp(r.centers, r.v, sig) > 0.3 + 0.6).astype(int)
        t_bits = (np.interp(r.centers, r.v, kap) > 0).astype(int)
        acc["head_speed"].append(np.mean(s_bits == sw))
        acc["head_turn"].append(np.mean(t_bits == tw))
        # frame reader
        feat = frame_feat(r)
        feat = feat + rng.normal(0, SHAPE_NOISE, feat.size)
        fs, ft = frame_decode(feat, words[js])
        acc["frame_speed"].append(np.mean(fs == sw))
        acc["frame_turn"].append(np.mean(ft == tw))
    res = {k: float(np.mean(val)) for k, val in acc.items()}
    res["posed"] = posed
    rows.append(res)
    print("random pose" if posed else "lab pose   ", {k: round(v, 3) for k, v in res.items() if k != "posed"})

fig, ax = plt.subplots(figsize=(9, 4.3))
keys = ["timing_speed", "head_speed", "head_turn", "frame_speed", "frame_turn"]
lab = ["timing head\nspeed", "sweep head\nspeed", "sweep head\nturning", "frame reader\nspeed", "frame reader\nturning"]
x = np.arange(len(keys))
ax.bar(x - 0.2, [rows[0][k] for k in keys], 0.4, color="#89c2d9", label="pose known (lab frame)")
ax.bar(x + 0.2, [rows[1][k] for k in keys], 0.4, color="#2a6f97", label="random SL(2) pose per ring")
ax.axhline(0.5, color="#999", ls="--", lw=1)
ax.set_xticks(x, lab, fontsize=9)
ax.set_ylim(0, 1.05)
ax.set_ylabel("per-bit accuracy (0.5 = coin flip)")
ax.set_title("Three readers on clock-law rings")
ax.legend(loc="lower left", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "exp6_heads.png"), dpi=130)
with open(os.path.join(OUT, "exp6_heads.json"), "w") as fh:
    json.dump(dict(rows=rows, time_noise=TIME_NOISE, shape_noise=SHAPE_NOISE,
                   write_jitter=JITTER, smooth=SMOOTH), fh, indent=1)
