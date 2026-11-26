"""
exp2_capacity.py -- a deadline makes a finite memory.

A cone: Y generators (channels), each carrying K radial modes in 2
polarizations.  Writing texture delays the corner clock (exp1).  Impose a
deadline: mean clock  u-bar* <= ell.  Count how many distinct quantum
states fit.

Quantum of each mode: the paper's Gaussian width  (Delta q_k)^2 = 1/(2 s k),
s = A/(4 G hbar)  (eq. 4.32: "the variance has the short wavelength dependence
of the squared amplitude of one graviton").  In units where l_P = 1, a corner
of radius b has s = pi b^2.  n quanta in a normal mode cost n * nu_j of
clock, where nu_j are the normal-mode costs of the quadratic clock form
(exp1 C) measured against that width.

What we look for:
  1. capacity saturates as K -> infinity  (fine modes are frozen out:
     one quantum already costs more than the slack)       -> UV finiteness
  2. log d vs slack follows coloured-partition growth
  3. at fixed deadline, which corner size holds the most?
"""
import json
import math
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kartiokello import cone  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
eps = 0.1
KMAX = 400
M_full = cone.mode_cost_matrix(KMAX, eps, n=20001)


def normal_costs(K, b):
    """Clock cost (in units of l_P) of one quantum in each normal mode,
    one polarization of one generator, corner radius b (s = pi b^2)."""
    s = math.pi * b * b
    k = np.arange(1, K + 1)
    D = np.diag(np.sqrt(1.0 / (2 * s * k)))
    # clock excess = b * a^T M a ; vacuum covariance diag(1/(2sk));
    # n quanta in normal mode j add 2 * n * lambda_j * b
    lam = np.linalg.eigvalsh(D @ M_full[:K, :K] @ D)
    return np.sort(2.0 * b * lam)


def count_states(costs, colors, slack, unit):
    """Number of occupation-number states with sum n_j * cost_j <= slack,
    each cost appearing `colors` times (generators x polarizations).
    Exact DP on a grid of size `unit`; returns log(count)."""
    N = int(slack / unit)
    f = np.zeros(N + 1)
    f[0] = 1.0
    logscale = 0.0
    for c in costs:
        ci = max(1, int(round(c / unit)))
        if ci > N:
            continue  # frozen: one quantum already breaks the deadline
        for _ in range(colors):
            # multiply by 1/(1-x^ci): cumulative sum along each residue class
            pad = (-len(f)) % ci
            g = np.concatenate([f, np.zeros(pad)]).reshape(-1, ci)
            f = np.cumsum(g, axis=0).reshape(-1)[: N + 1]
            m = f.max()
            if m > 1e250:
                f /= m
                logscale += math.log(m)
    return logscale + math.log(f.sum()), sum(1 for c in costs if c <= slack)


results = {}

# ---- 1. saturation in K ----------------------------------------------------
b, Y, ell = 6.0, 4, 1.25 * (1 - eps) * 6.0
slack = ell - (1 - eps) * b
c1 = normal_costs(1, b)[0]
unit = c1 / 6
rows = []
for K in [1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 320, 400]:
    logd, active = count_states(normal_costs(K, b), 2 * Y, slack, unit)
    rows.append(dict(K=K, logd=logd, active_modes=active))
    print(f"K={K:4d}  active modes/pol={active:3d}  log d={logd:8.2f}")
results["saturation"] = dict(b=b, Y=Y, ell=ell, slack=slack, rows=rows)
# Weyl estimate: local frequency xi is affordable while w(v)*xi <~ lambda,
# w = v(1-v)/4 -> count ~ lambda * int dv / (v(1-v)), log-divergent at S.
# So with a corner cutoff 1-v >~ 1/K the active-mode count grows ~ log K.
big = [r for r in rows if r["K"] >= 64]
sl = np.polyfit(np.log([r["K"] for r in big]), [r["active_modes"] for r in big], 1)[0]
results["active_per_e_fold_of_K"] = float(sl)
print("active modes per e-fold of K (K>=64):", sl)

# ---- 2. growth with slack ---------------------------------------------------
rows2 = []
costs = normal_costs(KMAX, b)
for frac in np.linspace(0.02, 0.6, 14):
    sl = frac * (1 - eps) * b
    logd, active = count_states(costs, 2 * Y, sl, c1 / 6)
    Nq = sl / costs[0]
    # Meinardus/Hardy-Ramanujan for C colours with linear costs nu_k = k*nu1:
    # log d ~ pi*sqrt(2*C*N/3)   (N = slack/nu1)
    rows2.append(dict(frac=frac, slack=sl, N=Nq, logd=logd,
                      hr=math.pi * math.sqrt(2 * 2 * Y * Nq / 3)))
    print(f"slack={sl:6.2f}  N={Nq:7.1f}  log d={logd:8.2f}  HR={rows2[-1]['hr']:8.2f}")
results["growth"] = rows2
xs = np.log([r["slack"] for r in rows2[4:]]); ys = np.log([r["logd"] for r in rows2[4:]])
results["growth_exponent"] = float(np.polyfit(xs, ys, 1)[0])
print("log d ~ slack^", results["growth_exponent"])

# ---- 3. best corner at fixed deadline ----------------------------------------
rows3 = []
ell3 = 14.0
for b3 in np.linspace(2.0, ell3 / (1 - eps) * 0.98, 22):
    sl = ell3 - (1 - eps) * b3
    cs = normal_costs(120, b3)
    logd, active = count_states(cs, 2 * Y, sl, cs[0] / 4)
    rows3.append(dict(b=b3, vacuum_clock=(1 - eps) * b3, slack=sl, logd=logd,
                      active=active))
    print(f"b={b3:6.2f}  vac clock={(1-eps)*b3:6.2f}  slack={sl:6.2f}  log d={logd:8.2f}")
results["corner"] = dict(ell=ell3, rows=rows3)
best = max(rows3, key=lambda r: r["logd"])
results["corner"]["best_vacuum_clock_over_ell"] = best["vacuum_clock"] / ell3
print("best corner: vacuum clock / deadline =", best["vacuum_clock"] / ell3)

# ---- plots -------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
r = results["saturation"]["rows"]
ax[0].semilogx([x["K"] for x in r], [x["logd"] for x in r], "o-", color="#2a6f97")
ax[0].set_xlabel("radial modes offered per channel (K)")
ax[0].set_ylabel("log (number of states under deadline)")
ax[0].set_title("1. fine modes mostly freeze out (log leak at S)")
r = results["growth"]
ax[1].loglog([x["slack"] for x in r], [x["logd"] for x in r], "o", color="#2a6f97", label="exact count")
g = results["growth_exponent"]
x0 = np.array([r[0]["slack"], r[-1]["slack"]])
ax[1].loglog(x0, r[-1]["logd"] * (x0 / x0[-1]) ** g, "-", color="#c44536",
             label=f"fit: log d ~ slack^{g:.2f}")
ax[1].set_xlabel("clock slack  ℓ − (1−ε)b")
ax[1].set_ylabel("log d")
ax[1].set_title("2. growth with slack (partition-like)")
ax[1].legend()
r = results["corner"]["rows"]
ax[2].plot([x["vacuum_clock"] / ell3 for x in r], [x["logd"] for x in r], "o-", color="#2a6f97")
ax[2].axvline(0.5, color="#999", lw=1, ls="--")
ax[2].set_xlabel("corner's own clock (1−ε)b  /  deadline ℓ")
ax[2].set_ylabel("log d")
ax[2].set_title("3. at a fixed deadline, which corner holds most")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "exp2_capacity.png"), dpi=130)
with open(os.path.join(OUT, "exp2_capacity.json"), "w") as fh:
    json.dump(results, fh, indent=1)
