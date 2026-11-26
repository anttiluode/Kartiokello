"""
exp7_gears.py -- self-generated gears: rings that mesh by content.

A ring's speed is not a parameter: its segment times come from what it
stores (T_seg = 2 rho int_seg e^{Xi}).  Two rings meeting at a junction run at
the ratio of their segment times -- a log gear ratio eta = log(a/b) that the
content generated.

  A. junction physics.  Both rings play the same scale-free field
     (correlation -1/du^2), each at its own rate.  The transmitted
     cross-correlation, relative to equal rates, is 4ab/(a+b)^2 =
     sech^2(log(a/b)/2).  Checked with exact smeared correlators.
  B. positional code.  Xi is cumulative, so a bit written early rescales
     every later segment: ring segment times are a most-significant-bit-first
     code.  Mesh vs which bit differs.
  C. content-addressed recall by mesh: store M rings, query with a noisy,
     partly wrong word, pick the ring that meshes best.  Many junctions
     (one per segment) vs a single junction (lap time only).
  D. recall as synchrony: the query ring is a phase oscillator coupled to every
     stored ring with strength c * mesh; the ring it phase-locks to is the
     recalled one.
"""
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kartiokello import rings  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
rng = np.random.default_rng(21)
NB, GAIN, JITTER = 8, 8.0, 0.10
centers = np.linspace(0.2, 0.9, NB)
taps = np.r_[0.15, (centers[1:] + centers[:-1]) / 2, 1.0]  # one bump per segment
res = {}

# ------------------------------------------------------------------ A
tau = 0.05


def C(x):  # spectrum omega e^{-tau omega}  ->  -1/x^2 at x >> tau
    return (tau ** 2 - x ** 2) / (tau ** 2 + x ** 2) ** 2


def junction_corr(a, b, d=4.0, w=0.5):
    """sigma_a(u) = sigma(u/a)/a on the left at -d, sigma_b(u) = sigma(u/b)/b
    on the right at +d, both smeared with Gaussians of width w."""
    g = np.linspace(-4 * w, 4 * w, 161)
    wt = np.exp(-g ** 2 / (2 * w ** 2))
    wt /= wt.sum()
    U, V = np.meshgrid(-d + g, d + g, indexing="ij")
    return np.sum(np.outer(wt, wt) * C(V / b - U / a)) / (a * b)


ratios = np.geomspace(1 / 8, 8, 25)
meas = np.array([junction_corr(r, 1.0) / junction_corr(1.0, 1.0) for r in ratios])
pred = 4 * ratios / (1 + ratios) ** 2
res["A"] = dict(ratios=ratios.tolist(), measured=meas.tolist(), predicted=pred.tolist(),
                max_abs_err=float(np.max(np.abs(meas - pred))))
print("A. junction: max |measured - 4ab/(a+b)^2| =", res["A"]["max_abs_err"])

# ------------------------------------------------------------------ B
base_word = np.array([1, 0, 1, 1, 0, 1, 0, 1])
base = rings.Ring(base_word, np.zeros(NB, int), gain=GAIN)
tb = base.segment_times(taps)
pos = []
for i in range(NB):
    w2 = base_word.copy()
    w2[i] ^= 1
    r = rings.Ring(w2, np.zeros(NB, int), gain=GAIN)
    pos.append(rings.mesh(tb, r.segment_times(taps)))
res["B"] = dict(mesh_by_flipped_bit=pos, lap=base.lap)
# two competing effects: an early bump rescales more segments after it, but
# its own Xi is weighted by s (small early).  Net weight peaks mid-ring.
print("B. mesh when bit i is flipped:", np.round(pos, 3))

# ------------------------------------------------------------------ C
M = 24
all_words = np.array([[(n >> (NB - 1 - k)) & 1 for k in range(NB)] for n in range(2 ** NB)])
store_words = all_words[rng.choice(2 ** NB, M, replace=False)]  # distinct words
store = [rings.Ring(w, np.zeros(NB, int), gain=GAIN) for w in store_words]
store_seg = np.array([r.segment_times(taps) for r in store])
store_lap = np.array([r.lap for r in store])
rowsC = []
for flips in [0, 1, 2]:
    hit_multi = hit_single = hit_ham = 0
    trials = 150
    for _ in range(trials):
        i = rng.integers(M)
        w = store_words[i].copy()
        if flips:
            w[rng.choice(NB, flips, replace=False)] ^= 1
        q = rings.Ring(w, np.zeros(NB, int), gain=GAIN, jitter=JITTER, rng=rng)
        qs = q.segment_times(taps)
        k_multi = [rings.mesh(qs, s) for s in store_seg]
        k_single = [rings.mesh([q.lap], [l]) for l in store_lap]
        hit_multi += int(np.argmax(k_multi) == i)
        hit_single += int(np.argmax(k_single) == i)
        ham = np.sum(store_words != w, 1)
        hit_ham += int(np.argmin(ham + 1e-3 * rng.random(M)) == i)
    rowsC.append(dict(flips=flips, mesh_many_junctions=hit_multi / trials,
                      mesh_lap_only=hit_single / trials, hamming_oracle=hit_ham / trials))
    print(f"C. flips={flips}: many-junction mesh {hit_multi/trials:.3f} | lap-only {hit_single/trials:.3f}"
          f" | Hamming oracle {hit_ham/trials:.3f}")
res["C"] = dict(M=M, rows=rowsC)

# ------------------------------------------------------------------ D
# query oscillator phase phi_q, stored rings rotate freely at 2 pi / lap_j.
# dphi_q/dt = w_q + c * sum_j K_j sin(phi_j - phi_q)   (Kuramoto, one learner)
# with K_j = mesh^NPASS: a single pass through one junction is too gentle
# (mesh 0.8-0.95 for wrong rings), ten passes in series sharpen it.
# Readout per stored ring: in-phase alignment  A_j = < cos(phi_q - phi_j) >.
NPASS = 10  # the shared signal crosses the junction NPASS times -> mesh^NPASS


def lock_trial(i, flips, c=1.0, T=300.0, dt=0.02):
    w = store_words[i].copy()
    if flips:
        w[rng.choice(NB, flips, replace=False)] ^= 1
    q = rings.Ring(w, np.zeros(NB, int), gain=GAIN, jitter=JITTER, rng=rng)
    K = np.array([rings.mesh(q.segment_times(taps), s) for s in store_seg]) ** NPASS
    om_j = 2 * np.pi / store_lap
    om_q = 2 * np.pi / q.lap
    phi_j0 = rng.uniform(0, 2 * np.pi, M)
    phq = rng.uniform(0, 2 * np.pi)
    n = int(T / dt)
    acc = np.zeros(M, complex)
    cnt = 0
    for step in range(n):
        t = step * dt
        ph = phi_j0 + om_j * t
        phq += dt * (om_q + c * np.sum(K * np.sin(ph - phq)))
        if t > T / 2:
            acc += np.exp(1j * (phq - ph))
            cnt += 1
    # in-phase alignment, not just a constant lag: rings that merely share the
    # target's frequency get random offsets and average out
    align = np.real(acc / cnt)
    return align, K, om_q, om_j


rowsD = []
example = None
for flips in [0, 1]:
    hits = 0
    margins = []
    for t in range(40):
        i = rng.integers(M)
        plv, K, om_q, om_j = lock_trial(i, flips)
        hits += int(np.argmax(plv) == i)
        others = np.delete(plv, i)  # (plv holds the alignment A_j)
        margins.append(plv[i] - others.max())
        if example is None and flips == 0:
            example = dict(i=int(i), plv=plv.tolist(), K=K.tolist(), dom=(om_j - om_q).tolist())
    rowsD.append(dict(flips=flips, aligned_to_target=hits / 40, mean_margin=float(np.mean(margins))))
    print(f"D. flips={flips}: query aligns best with the stored ring in {hits}/40 trials,"
          f" mean alignment margin {np.mean(margins):.3f}")
res["D"] = dict(rows=rowsD, example=example, npass=NPASS)

# ------------------------------------------------------------------ plots
fig, ax = plt.subplots(1, 4, figsize=(19, 4.3))
ax[0].semilogx(ratios, pred, "-", color="#222", lw=2, label="4ab/(a+b)²")
ax[0].semilogx(ratios, meas, "o", color="#2a6f97", ms=4, label="smeared junction correlator")
ax[0].set_xticks([1 / 8, 1 / 4, 1 / 2, 1, 2, 4, 8], ["1/8", "1/4", "1/2", "1", "2", "4", "8"])
ax[0].minorticks_off()
ax[0].set_xlabel("segment-time ratio a/b (= gear ratio)")
ax[0].set_ylabel("transmitted correlation / equal rates")
ax[0].set_title("A. what a junction passes")
ax[0].legend(fontsize=8)
ax[1].bar(np.arange(NB), pos, color="#2a6f97")
ax[1].set_xlabel("which bit differs (0 = written first)")
ax[1].set_ylabel("mesh with the original ring")
ax[1].set_title("B. which bits weigh most (Xi cumulative, weight s)")
x = np.arange(len(rowsC))
ax[2].bar(x - 0.27, [r["mesh_many_junctions"] for r in rowsC], 0.27, color="#2a6f97", label="mesh, one junction per segment")
ax[2].bar(x, [r["mesh_lap_only"] for r in rowsC], 0.27, color="#c44536", label="mesh, lap time only")
ax[2].bar(x + 0.27, [r["hamming_oracle"] for r in rowsC], 0.27, color="#aaa", label="Hamming oracle (true bits)")
ax[2].set_xticks(x, [f"{r['flips']} wrong bits" for r in rowsC])
ax[2].set_ylabel(f"recall accuracy (M = {M})")
ax[2].set_title("C. content-addressed recall")
ax[2].legend(fontsize=7)
ax[2].set_ylim(0, 1.05)
ex = res["D"]["example"]
plv = np.array(ex["plv"])
cols = ["#c44536" if j == ex["i"] else "#2a6f97" for j in range(M)]
ax[3].scatter(np.array(ex["K"]), plv, c=cols, s=22)
ax[3].set_xlabel(f"coupling = mesh^{NPASS}")
ax[3].set_ylabel("in-phase alignment with the query")
ax[3].set_title("D. recall as synchrony (red = stored match)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "exp7_gears.png"), dpi=130)
with open(os.path.join(OUT, "exp7_gears.json"), "w") as fh:
    json.dump(res, fh, indent=1)
