"""
cone.py -- the gravitational clock of a null cone, stripped to its geometry.

Source: V. Chandrasekaran, "An algebraic quantization of gravity from the null
cone", arXiv:2611.34924, sections 3.2 and 4.3.

On each null generator y the radiative data is the unimodular conformal metric
of the cut,

    qbar = [[ e^{z1},        e^{z1} z2              ],
            [ e^{z1} z2,     e^{-z1} + e^{z1} z2^2  ]]          (4.21a)

det qbar = 1, so qbar is an ellipse of fixed area: z1 sets the stretch, z2 the
shear.  The pair (z1, z2) lives in the hyperbolic plane H^2 with metric

    g = dz1^2 + e^{2 z1} dz2^2                                   (4.21c)

(constant curvature -1; y = e^{-z1} turns it into the upper half plane).

Raychaudhuri along the generator, written in the area coordinate v = rho/rho_S,
gives the shear delay

    Xi(v) = 1/4 * int_eps^v  s |dz/ds|_H^2 ds        >= 0      (4.22, 3.26c)
    u*    = rho_S * int_eps^1 exp(Xi(v)) dv                     (3.27)

so texture carried along a channel costs arrival time, exponentially and
cumulatively.  Everything here is classical and exact; nothing is quantum.
"""
from __future__ import annotations

import numpy as np

# ----------------------------------------------------------------------------
# grids and texture
# ----------------------------------------------------------------------------


def vgrid(eps: float = 0.1, n: int = 2001) -> np.ndarray:
    """Area coordinate from the cap edge (v = eps) to the corner S (v = 1)."""
    return np.linspace(eps, 1.0, n)


def mode(v: np.ndarray, k: int, eps: float) -> np.ndarray:
    """Radial sine mode k, zero at the cap edge and at the corner (data fixed
    at both ends, as in appendix D.3)."""
    return np.sin(k * np.pi * (v - eps) / (1.0 - eps))


def dmode(v: np.ndarray, k: int, eps: float) -> np.ndarray:
    L = 1.0 - eps
    return (k * np.pi / L) * np.cos(k * np.pi * (v - eps) / L)


def texture(v: np.ndarray, a: np.ndarray, b: np.ndarray, eps: float):
    """z1 = sum_k a_k phi_k(v),  z2 = sum_k b_k phi_k(v)  (k = 1..K)."""
    z1 = np.zeros_like(v)
    z2 = np.zeros_like(v)
    for k, (ak, bk) in enumerate(zip(a, b), start=1):
        if ak:
            z1 += ak * mode(v, k, eps)
        if bk:
            z2 += bk * mode(v, k, eps)
    return z1, z2


# ----------------------------------------------------------------------------
# the clock
# ----------------------------------------------------------------------------


def _cumtrapz(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    out = np.zeros_like(y)
    out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))
    return out


def hyperbolic_speed2(v, z1, z2):
    """|dz/dv|^2 in the H^2 metric diag(1, e^{2 z1})."""
    d1 = np.gradient(z1, v, edge_order=2)
    d2 = np.gradient(z2, v, edge_order=2)
    return d1 ** 2 + np.exp(2.0 * z1) * d2 ** 2


def xi_profile(v, z1, z2):
    """Xi(v) = 1/4 int_eps^v s |z'|_H^2 ds."""
    return _cumtrapz(0.25 * v * hyperbolic_speed2(v, z1, z2), v)


def clock(v, z1, z2, rhoS: float = 1.0):
    """Corner clock reading u* and the affine parameter u(v) along the
    generator, with u = 0 and d rho/du = 1 at the cap edge (3.27)."""
    Xi = xi_profile(v, z1, z2)
    u = rhoS * _cumtrapz(np.exp(Xi), v)
    return u[-1], u, Xi


def quadratic_cost(v, z1, z2):
    """Small-texture clock excess per unit rho_S:
        u*/rho_S - (1 - eps)  ~=  int_eps^1 Xi dv  =  1/4 int s(1-s)|z'|^2 ds
    (swap the two integrals).  This is the exact second-order term."""
    return np.trapezoid(0.25 * v * (1.0 - v) * hyperbolic_speed2(v, z1, z2), v)


def mode_cost_matrix(K: int, eps: float, n: int = 4001) -> np.ndarray:
    """M_kl = 1/4 int s(1-s) phi_k' phi_l' ds, the clock cost of radial modes
    (each polarization separately, at z1 ~ 0)."""
    v = vgrid(eps, n)
    w = 0.25 * v * (1.0 - v)
    D = np.array([dmode(v, k, eps) for k in range(1, K + 1)])
    return np.einsum("in,jn,n->ij", D, D * w, np.gradient(v))


# ----------------------------------------------------------------------------
# geometry helpers
# ----------------------------------------------------------------------------


def qbar(z1, z2):
    e = np.exp(z1)
    return np.array([[e, e * z2], [e * z2, 1.0 / e + e * z2 ** 2]])


def from_qbar(q):
    """Inverse of (4.21a)."""
    z1 = np.log(q[0, 0])
    z2 = q[0, 1] / q[0, 0]
    return z1, z2


def isometry(z1, z2, M):
    """Act with M in SL(2,R) on the ellipse field: qbar -> M qbar M^T.
    This is an isometry of H^2, so Xi and the clock must not change."""
    out1 = np.empty_like(z1)
    out2 = np.empty_like(z2)
    for i in range(len(z1)):
        q = M @ qbar(z1[i], z2[i]) @ M.T
        out1[i], out2[i] = from_qbar(q)
    return out1, out2


def random_sl2(rng) -> np.ndarray:
    A = rng.normal(size=(2, 2))
    if np.linalg.det(A) < 0:
        A[:, 0] *= -1
    return A / np.sqrt(np.linalg.det(A))


# ----------------------------------------------------------------------------
# independent check: integrate Raychaudhuri in the affine parameter
# ----------------------------------------------------------------------------


def raychaudhuri_affine(z1_of_v, z2_of_v, dz1_of_v, dz2_of_v, eps, rhoS=1.0,
                        du=2e-5, umax=50.0):
    """Integrate  rho'' = -(rho/4) |dz/du|_H^2   (3.25f with 1/8 tr = 1/4 g)
    in the affine parameter u, starting from rho = eps*rhoS, rho' = 1, until
    rho reaches rho_S.  z is given as a function of v = rho/rho_S, so
    dz/du = z'(v) * rho'/rho_S.  Returns the affine parameter at the corner.
    This does not use the closed-form clock at all."""

    def acc(rho, p):
        v = rho / rhoS
        s1 = dz1_of_v(v) * p / rhoS
        s2 = dz2_of_v(v) * p / rhoS
        return -(rho / 4.0) * (s1 ** 2 + np.exp(2 * z1_of_v(v)) * s2 ** 2)

    rho, p, u = eps * rhoS, 1.0, 0.0
    while rho < rhoS and u < umax:
        # RK4 on (rho, p)
        k1r, k1p = p, acc(rho, p)
        k2r, k2p = p + 0.5 * du * k1p, acc(rho + 0.5 * du * k1r, p + 0.5 * du * k1p)
        k3r, k3p = p + 0.5 * du * k2p, acc(rho + 0.5 * du * k2r, p + 0.5 * du * k2p)
        k4r, k4p = p + du * k3p, acc(rho + du * k3r, p + du * k3p)
        rn = rho + du / 6 * (k1r + 2 * k2r + 2 * k3r + k4r)
        pn = p + du / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
        if rn >= rhoS:  # linear interpolation to the corner
            frac = (rhoS - rho) / (rn - rho)
            return u + frac * du, pn
        rho, p, u = rn, pn, u + du
        if p <= 0:
            return np.inf, p  # turning point before S
    return u, p
