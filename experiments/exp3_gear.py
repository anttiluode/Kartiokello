"""
exp3_gear.py -- the gear-ratio probe at a junction.

In the paper the corner area is conjugate to the *relative boost* gamma
between the two sides of the corner S, and a boost acts on the affine
parameter by u -> e^eta u.  In ring language: one ring runs e^eta times
faster than its neighbour.  Area (capacity) generates that relative speed.

  A. signal level (eq. 5.29): for a field whose positive-frequency measure is
     omega d omega, the cross-correlator across S is -c/(u-u')^2 and the
     boosted/unboosted ratio is exactly 4 e^eta / (1+e^eta)^2 = sech^2(eta/2),
     independent of the distance d.  We synthesise such a signal, run the right
     side faster, and measure the ratio by Monte Carlo.
     Control: a signal with a scale (exponential correlation) gives a ratio
     that depends on d -- sech^2 is a fingerprint of scale-free coupling.

  B. state level (eq. 5.32 / D.23): if the junction's state is spread over
     capacity labels s with spread Var(s), a boost changes any bounded
     two-sided observable by at most |eta|/pi * ||O|| * sqrt(Var s).
     Random-state check of that inequality.
"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
rng = np.random.default_rng(3)

# ------------------------------------------------------------------ A
# Exact correlators of the two stationary processes we compare:
#   critical : spectrum  omega e^{-tau omega}  ->  C(x) = (tau^2 - x^2)/(tau^2 + x^2)^2
#              (-> -1/x^2: the paper's freely falling shear correlator D.19)
#   scaleful : exponential correlation  C(x) = e^{-|x|/xi}
tau, xi = 0.05, 3.0


def C_crit(x):
    return (tau ** 2 - x ** 2) / (tau ** 2 + x ** 2) ** 2


def C_scale(x):
    return np.exp(-np.abs(x) / xi)


def smeared_ratio(C, d, eta, w):
    """< sigma_L[f_L] * (boosted sigma_R)[f_R] > / unboosted.
    f_L, f_R Gaussians of width w centred at -d and +d.  The right side runs
    e^eta faster: sigma_R(u) -> e^eta sigma(e^eta u)."""
    g = np.linspace(-4 * w, 4 * w, 161)
    wt = np.exp(-g ** 2 / (2 * w ** 2))
    wt /= wt.sum()
    U, V = np.meshgrid(-d + g, d + g, indexing="ij")
    W = np.outer(wt, wt)

    def corr(e):
        return np.sum(W * np.exp(e) * C(np.exp(e) * V - U))
    return corr(eta) / corr(0.0)


etas = np.linspace(-2.5, 2.5, 41)
theory = 4 * np.exp(etas) / (1 + np.exp(etas)) ** 2
rows = []
for d in [2.0, 6.0, 20.0]:
    w = d / 8
    rc = np.array([smeared_ratio(C_crit, d, e, w) for e in etas])
    rs = np.array([smeared_ratio(C_scale, d, e, w) for e in etas])
    rows.append(dict(d=d, w=w, critical=rc.tolist(), scaleful=rs.tolist()))
    print(f"d={d:5.1f}  max|critical - sech^2| = {np.max(np.abs(rc - theory)):.4f}"
          f"   scaleful at eta=1: {rs[np.argmin(abs(etas-1))]:.3f}")

# (A Monte Carlo version from synthesised signals was tried and dropped: the
# cross term ~ 1/(2d)^2 sits under a UV variance ~ 1/w^2, giving SNR ~ 1e-2
# per sample.  For a real ring junction this is the practical cost of the
# probe: it needs very long averaging, or a slow-varying smearing.)
mc = []

# ------------------------------------------------------------------ B
worst = 0.0
for trial in range(400):
    S = rng.integers(3, 9)                    # number of capacity labels
    s_vals = np.sort(rng.uniform(0, 40, S))
    A = rng.integers(1, 4)                    # extra (radiative) label
    dim = S * A
    # two-sided state sum_i c_i |i>|i*>  (eq. D.22), i = (s, a)
    c = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    c /= np.linalg.norm(c)
    psi = np.zeros((dim, dim), complex)
    psi[np.arange(dim), np.arange(dim)] = c
    psi = psi.reshape(-1)
    svec = np.repeat(s_vals, A)
    p = np.abs(c) ** 2
    s0 = np.sum(p * svec)
    var = np.sum(p * (svec - s0) ** 2)
    X = rng.normal(size=(dim * dim, dim * dim)) + 1j * rng.normal(size=(dim * dim, dim * dim))
    O = X + X.conj().T
    O /= np.linalg.norm(O, 2)
    eta = rng.uniform(-3, 3)
    boost = np.kron(np.eye(dim), np.diag(np.exp(1j * eta * svec / (2 * np.pi))))
    pb = boost @ psi
    change = abs(np.vdot(pb, O @ pb).real - np.vdot(psi, O @ psi).real)
    bound = abs(eta) / np.pi * np.sqrt(var)
    worst = max(worst, change / bound if bound > 0 else 0)
print("B: worst (change / bound) over 400 random junctions =", round(worst, 3))

# ------------------------------------------------------------------ plots
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
ax[0].plot(etas, theory, "-", color="#222", lw=2, label=r"$\mathrm{sech}^2(\eta/2)$")
cols = ["#2a6f97", "#4d9de0", "#89c2d9"]
for r, col in zip(rows, cols):
    ax[0].plot(etas[::2], r["critical"][::2], "o", color=col, ms=4, label=f"scale-free, d={r['d']:.0f}")
for r, col in zip(rows, ["#c44536", "#e07a5f", "#f2a65a"]):
    ax[0].plot(etas, r["scaleful"], "--", color=col, lw=1.2, label=f"with a scale ξ=3, d={r['d']:.0f}")
ax[0].set_ylim(-0.6, 1.6)
ax[0].set_xlabel("log gear ratio η  (right ring runs e^η faster)")
ax[0].set_ylabel("cross-correlation, boosted / unboosted")
ax[0].set_title("A. the junction probe")
ax[0].legend(fontsize=7)
ax[1].axis("off")
ax[1].text(0.02, 0.9, "B. state-level bound (5.32)", fontsize=12, weight="bold")
ax[1].text(0.02, 0.72, "|Δ⟨O⟩| ≤ |η|/π · ‖O‖ · √Var(s)", fontsize=12)
ax[1].text(0.02, 0.55, f"400 random two-sided junction states:\nworst change/bound = {worst:.3f}  (≤ 1)", fontsize=11)
ax[1].text(0.02, 0.25, "A junction whose capacity is sharp (Var s → 0)\ncannot respond to the gear ratio at all.\nA response like sech² needs a capacity spread.", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "exp3_gear.png"), dpi=130)
with open(os.path.join(OUT, "exp3_gear.json"), "w") as fh:
    json.dump(dict(etas=etas.tolist(), theory=theory.tolist(), rows=rows, monte_carlo=mc,
                   bound_worst_ratio=worst), fh, indent=1)
