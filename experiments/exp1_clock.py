"""
exp1_clock.py -- is the cone clock what the paper says it is?

  A. closed form u* = rho_S int e^Xi dv  vs.  direct RK4 of Raychaudhuri in u
  B. SL(2,R) blindness: rotating/stretching the whole ellipse field leaves
     the clock unchanged (H^2 isometry)
  C. second-order cost: u*/rho_S - (1-eps) vs 1/4 int s(1-s)|z'|^2
  D. "early shear keeps costing": same bump placed early vs late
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
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(12)
eps = 0.1
v = cone.vgrid(eps, 4001)
K = 6

# ---------------------------------------------------------------- A
rowsA = []
for trial in range(12):
    scale = 10 ** rng.uniform(-1.5, -0.3)
    a = rng.normal(size=K) * scale / np.arange(1, K + 1)
    b = rng.normal(size=K) * scale / np.arange(1, K + 1)
    z1, z2 = cone.texture(v, a, b, eps)
    ustar, _, Xi = cone.clock(v, z1, z2)

    def f(coefs, d=False):
        if d:
            return lambda x: sum(c * cone.dmode(np.array([x]), k, eps)[0]
                                 for k, c in enumerate(coefs, 1))
        return lambda x: sum(c * cone.mode(np.array([x]), k, eps)[0]
                             for k, c in enumerate(coefs, 1))

    u_rk, _ = cone.raychaudhuri_affine(f(a), f(b), f(a, True), f(b, True), eps,
                                       du=5e-4)
    rowsA.append(dict(scale=scale, Xi1=float(Xi[-1]), closed=float(ustar),
                      rk4=float(u_rk), relerr=float(abs(ustar - u_rk) / u_rk)))
    print(f"A {trial:2d}  Xi(1)={Xi[-1]:8.4f}  closed={ustar:.6f}  rk4={u_rk:.6f}")

# ---------------------------------------------------------------- B
rowsB = []
a = np.array([0.4, -0.2, 0.15, 0, 0.05, 0])
b = np.array([0.0, 0.3, -0.1, 0.08, 0, 0.02])
z1, z2 = cone.texture(v, a, b, eps)
u0, _, _ = cone.clock(v, z1, z2)
for i in range(8):
    M = cone.random_sl2(rng)
    w1, w2 = cone.isometry(z1, z2, M)
    # the isometry moves the endpoints off (0,0) -- the clock only sees the
    # path, so we keep the moved path as is
    u1, _, _ = cone.clock(v, w1, w2)
    rowsB.append(dict(u_before=float(u0), u_after=float(u1),
                      relerr=float(abs(u1 - u0) / u0)))
    print(f"B {i}  u*={u0:.6f} -> {u1:.6f}")

# control: a genuine non-isometry (stretch the z1 axis) must change it
c1n, c2n = z1 * 1.5, z2
u_ctrl, _, _ = cone.clock(v, c1n, c2n)
print(f"B control (z1 *= 1.5): u*={u0:.6f} -> {u_ctrl:.6f}")

# ---------------------------------------------------------------- C
rowsC = []
for amp in np.geomspace(1e-3, 1.5, 25):
    z1, z2 = cone.texture(v, amp * a, amp * b, eps)
    ustar, _, _ = cone.clock(v, z1, z2)
    rowsC.append(dict(amp=float(amp), exact=float(ustar - (1 - eps)),
                      quad=float(cone.quadratic_cost(v, z1, z2))))

# ---------------------------------------------------------------- D
rowsD = []
centers = np.linspace(0.2, 0.9, 15)
for c in centers:
    z1 = 0.6 * np.exp(-((v - c) / 0.04) ** 2)
    z2 = np.zeros_like(v)
    ustar, _, Xi = cone.clock(v, z1, z2)
    rowsD.append(dict(center=float(c), delay=float(ustar - (1 - eps)),
                      Xi1=float(Xi[-1])))

# ---------------------------------------------------------------- plots
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
ra = np.array([[r["closed"], r["rk4"]] for r in rowsA])
ax[0].plot(ra[:, 1], ra[:, 0], "o", color="#2a6f97")
lim = [ra.min() * 0.98, ra.max() * 1.02]
ax[0].plot(lim, lim, "-", color="#999", lw=1)
ax[0].set_xlabel("u* from RK4 of Raychaudhuri (affine)")
ax[0].set_ylabel(r"u* = $\rho_S\int e^{\Xi}dv$ (closed form)")
ax[0].set_title("A. clock formula vs direct focusing")

rc = np.array([[r["amp"], r["exact"], r["quad"]] for r in rowsC])
ax[1].loglog(rc[:, 0], rc[:, 1], "o", ms=4, label="exact delay", color="#2a6f97")
ax[1].loglog(rc[:, 0], rc[:, 2], "-", label=r"$\frac{1}{4}\int s(1-s)|z'|_H^2$", color="#c44536")
ax[1].set_xlabel("texture amplitude")
ax[1].set_ylabel("u*/ρ_S − (1−ε)")
ax[1].set_title("C. delay is quadratic, then exponential")
ax[1].legend()

rd = np.array([[r["center"], r["delay"]] for r in rowsD])
ax[2].plot(rd[:, 0], rd[:, 1], "o-", color="#2a6f97")
ax[2].set_xlabel("where the same bump sits (v)")
ax[2].set_ylabel("clock delay")
ax[2].set_title("D. same bump, different place: weight ~ s(1−s)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "exp1_clock.png"), dpi=130)

summary = dict(
    A_max_relerr=max(r["relerr"] for r in rowsA),
    B_max_relerr_isometry=max(r["relerr"] for r in rowsB),
    B_control_change=float(abs(u_ctrl - u0) / u0),
    C_quad_relerr_small=float(abs(rowsC[0]["exact"] - rowsC[0]["quad"]) / rowsC[0]["quad"]),
    D=rowsD, A=rowsA, B=rowsB, C=rowsC,
)
with open(os.path.join(OUT, "exp1_clock.json"), "w") as fh:
    json.dump(summary, fh, indent=1)
print({k: summary[k] for k in summary if not isinstance(summary[k], list)})
