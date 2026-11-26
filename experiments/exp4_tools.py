"""
exp4_tools.py -- two general tools lifted out of the paper.

  A. Fill ratio -> growth exponent  (eqs. 5.56-5.58, 5.61, 5.68-5.69)
     For ANY list of states with clock readings u_i and weights w_i, with
     Z(l) = sum_{u_i <= l} w_i:
         l d/dl log[ (1/l) int_0^l Z ] = <u>_l / (l - <u>_l)
     so if the mean reading fills a fraction q of the deadline, Z ~ l^{q/(1-q)}.
     Checked numerically, and the paper's own arithmetic q = 257/302 ->
     106/45 (Sen) checked with exact fractions.

  B. Sum before you expand  (eqs. 4.32-4.34)
     sum_k 2 (Dq_k)^4 e^{-2ik/s},  (Dq_k)^2 = 1/(2 s k)
        = Li2(e^{-2i/s}) / (2 s^2)            finite for every s > 0
     while expanding the phase first gives a third-order coefficient
        -(i/s^3) sum_k 1/k  ~  log N          divergent.
"""
import json
import os
from fractions import Fraction

import numpy as np
from scipy.special import spence
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
rng = np.random.default_rng(7)
res = {}

# ------------------------------------------------------------------ A
# states with a power-law density of readings, alpha chosen; weights random
alphas = [0.5, 1.0, 2.0, 3.0]
rowsA = []
for alpha in alphas:
    u = rng.uniform(0, 1, 400000) ** (1.0 / alpha) * 100.0  # Z(l) ~ l^alpha
    w = rng.uniform(0.5, 1.5, u.size)
    order = np.argsort(u)
    u, w = u[order], w[order]
    ells = np.linspace(20, 99, 40)
    Z = np.array([w[u <= l].sum() for l in ells])
    mean_u = np.array([np.sum(w[u <= l] * u[u <= l]) / w[u <= l].sum() for l in ells])
    q = mean_u / ells
    # identity: l d/dl log(int Z / l) vs <u>/(l-<u>)
    intZ = np.array([np.sum(w[u <= l] * (l - u[u <= l])) for l in ells])  # = int_0^l Z
    lhs = ells * Z / intZ - 1.0  # exact derivative: d/dl int_0^l Z = Z(l)
    rhs = mean_u / (ells - mean_u)
    expo_fit = np.polyfit(np.log(ells), np.log(Z), 1)[0]
    rowsA.append(dict(alpha=alpha, q_mean=float(q.mean()), predicted_alpha=float((q / (1 - q)).mean()),
                      fitted_alpha=float(expo_fit),
                      identity_max_relerr=float(np.max(np.abs(lhs - rhs) / rhs))))
    print(f"alpha={alpha}: q={q.mean():.4f}  q/(1-q)={np.mean(q/(1-q)):.3f}  fit={expo_fit:.3f}"
          f"  identity relerr={np.max(np.abs(lhs-rhs)/rhs):.2e}")
res["fill_ratio"] = rowsA

q = Fraction(257, 302)
coef = q / (2 * (1 - q))
x2 = Fraction(1)  # check q = 2x^2/(1+x^2)  <=>  x^2 = q/(2-q)
x2 = q / (2 - q)
res["paper_arithmetic"] = dict(
    q=str(q), log_coefficient=str(coef), fixed_mass=str(coef - Fraction(1, 2)),
    sen=str(Fraction(106, 45)), matches=(coef - Fraction(1, 2) == Fraction(106, 45)),
    x_squared=str(x2), x2_over_1_minus_x2=str(x2 / (1 - x2)))
print("paper:", res["paper_arithmetic"])

# ------------------------------------------------------------------ B
rowsB = []
for s in [2.0, 10.0, 50.0]:
    limit = spence(1 - np.exp(-2j / s)) / (2 * s * s)  # Li2(z) = spence(1-z)
    Ns = np.unique(np.geomspace(1, 2e6, 60).astype(int))
    k = np.arange(1, Ns.max() + 1)
    terms = np.exp(-2j * k / s) / (2 * s * s * k * k)
    partial = np.cumsum(terms)[Ns - 1]
    expanded3 = (-1j / s ** 3) * np.cumsum(1.0 / k)[Ns - 1]
    rowsB.append(dict(s=s, limit=[limit.real, limit.imag],
                      final_partial=[partial[-1].real, partial[-1].imag],
                      err=float(abs(partial[-1] - limit)),
                      expanded_at_Nmax=float(abs(expanded3[-1])),
                      expanded_at_N1000=float(abs(expanded3[np.searchsorted(Ns, 1000)]))))
    rowsB[-1]["Ns"] = Ns.tolist()
    rowsB[-1]["partial_err"] = np.abs(partial - limit).tolist()
    rowsB[-1]["expanded"] = np.abs(expanded3).tolist()
    print(f"s={s}: Li2 limit={limit:.6e}  |partial-limit| at N=2e6: {abs(partial[-1]-limit):.2e}"
          f"   |expanded 3rd order| grows {abs(expanded3[np.searchsorted(Ns,1000)]):.2e} -> {abs(expanded3[-1]):.2e}")
res["dilog"] = rowsB

# ------------------------------------------------------------------ plots
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
ra = res["fill_ratio"]
ax[0].plot([r["alpha"] for r in ra], [r["predicted_alpha"] for r in ra], "o", ms=8, color="#2a6f97",
           label="q/(1−q) from the mean fill only")
ax[0].plot([0, 3.3], [0, 3.3], "-", color="#999", lw=1, label="true exponent")
ax[0].set_xlabel("true growth exponent α  (Z(ℓ) ~ ℓ^α)")
ax[0].set_ylabel("exponent read off the fill ratio")
ax[0].set_title("A. fill ratio → growth exponent")
ax[0].legend()
for r, col in zip(rowsB, ["#2a6f97", "#4d9de0", "#89c2d9"]):
    ax[1].loglog(r["Ns"], r["partial_err"], "-", color=col, label=f"summed exactly, s={r['s']:.0f}")
    ax[1].loglog(r["Ns"], r["expanded"], "--", color=col, alpha=0.8)
ax[1].set_xlabel("number of radial modes N")
ax[1].set_ylabel("|partial − Li₂ limit|   (dashed: |3rd-order expansion|)")
ax[1].set_title("B. sum first: finite. expand first: log N")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "exp4_tools.png"), dpi=130)
with open(os.path.join(OUT, "exp4_tools.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=str)
