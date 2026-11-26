"""
rings.py -- clock-law rings and a frame-free sweep head.

A ring is a cone channel glued to its own time reflection at the corner
(the paper's C^dagger C gluing, fig. 26): a pulse runs cap -> corner -> cap,
so one lap takes
        T = 2 * rho * int_eps^1 e^{Xi(v)} dv.
The channel carries a path z(v) in H^2 (an ellipse that changes along it).
Any such path is fixed, up to an SL(2,R) "pose", by two functions:

    sigma(v)   speed  |dz/dv|_H         -> spends the clock  (speed lane)
    kappa(v)   geodesic curvature        -> free, invisible to timing (turning lane)

Readers
    timing head : lap / segment times at taps       -> sigma only (integrated)
    sweep head  : walks the ring and computes sigma(v), kappa(v) from the
                  ellipses it passes -- local differential invariants, so it
                  needs no global frame and is blind to the pose
    frame reader: compares raw ellipses (z1, z2) in a fixed lab frame
                  -> breaks as soon as the pose is unknown
"""
from __future__ import annotations

import numpy as np

from . import cone

EPS = 0.1


def vgrid(n=1501):
    return cone.vgrid(EPS, n)


def bumps(v, word, centers, width=0.05):
    out = np.zeros_like(v)
    for bit, c in zip(word, centers):
        out = out + bit * np.exp(-((v - c) / width) ** 2)
    return out


def path_from(v, sigma, kappa):
    """Curve in H^2 (metric dz1^2 + e^{2 z1} dz2^2) with speed sigma(v) and
    geodesic curvature kappa(v); starts at (0,0) heading along +z1.
    Tangent angle theta in the orthonormal frame (d/dz1, e^{-z1} d/dz2):
        dz1 = sigma cos(theta) dv,  dz2 = sigma e^{-z1} sin(theta) dv,
        dtheta = sigma (kappa - sin(theta)) dv.
    (Integrated with RK4 per step.)"""
    n = v.size
    dv = np.diff(v)
    z1 = np.zeros(n)
    z2 = np.zeros(n)
    th = 0.0

    def f(x, t, s, k):
        return s * np.cos(t), s * np.exp(-x) * np.sin(t), s * (k - np.sin(t))

    for i in range(n - 1):
        h = dv[i]
        s0, s1 = sigma[i], sigma[i + 1]
        k0, k1 = kappa[i], kappa[i + 1]
        sm, km = 0.5 * (s0 + s1), 0.5 * (k0 + k1)
        a1 = f(z1[i], th, s0, k0)
        a2 = f(z1[i] + 0.5 * h * a1[0], th + 0.5 * h * a1[2], sm, km)
        a3 = f(z1[i] + 0.5 * h * a2[0], th + 0.5 * h * a2[2], sm, km)
        a4 = f(z1[i] + h * a3[0], th + h * a3[2], s1, k1)
        z1[i + 1] = z1[i] + h / 6 * (a1[0] + 2 * a2[0] + 2 * a3[0] + a4[0])
        z2[i + 1] = z2[i] + h / 6 * (a1[1] + 2 * a2[1] + 2 * a3[1] + a4[1])
        th += h / 6 * (a1[2] + 2 * a2[2] + 2 * a3[2] + a4[2])
    return z1, z2


class Ring:
    """One ring: a speed word and a turning word written as bumps."""

    def __init__(self, speed_word, turn_word, rho=1.0, v=None, centers=None,
                 base=0.3, gain=1.2, kgain=3.0, jitter=None, rng=None, pose=None):
        self.v = vgrid() if v is None else v
        nb = len(speed_word)
        self.centers = np.linspace(0.2, 0.9, nb) if centers is None else centers
        sw = np.asarray(speed_word, float)
        if jitter is not None:
            sw = sw * rng.uniform(1 - jitter, 1 + jitter, nb)
        self.sigma = base + gain * bumps(self.v, sw, self.centers)
        self.kappa = kgain * bumps(self.v, 2 * np.asarray(turn_word) - 1, self.centers)
        self.rho = rho
        z1, z2 = path_from(self.v, self.sigma, self.kappa)
        if pose is not None:  # a global SL(2) pose: an isometry of H^2
            z1, z2 = cone.isometry(z1, z2, pose)
        self.z1, self.z2 = z1, z2
        ustar, self.u, self.Xi = cone.clock(self.v, z1, z2, rho)
        self.lap = 2.0 * ustar

    def segment_times(self, taps):
        """Transit times between taps (both legs of the lap)."""
        ut = np.interp(taps, self.v, self.u)
        return 2.0 * np.diff(np.concatenate([[0.0], ut]))


# ----------------------------------------------------------------------------
# readers
# ----------------------------------------------------------------------------


def _smooth(x, w):
    if w <= 1:
        return x
    k = np.exp(-0.5 * (np.arange(-3 * w, 3 * w + 1) / w) ** 2)
    k /= k.sum()
    xp = np.pad(x, 3 * w, mode="reflect", reflect_type="odd")
    return np.convolve(xp, k, mode="valid")


def sweep_head(v, z1, z2, noise=0.0, rng=None, smooth=6):
    """Walk the ring and compute the local invariants from the ellipses seen:
    speed sigma(v) and geodesic curvature kappa(v).  Uses only differences of
    neighbouring ellipses, never a global frame."""
    if noise:
        z1 = z1 + rng.normal(0, noise, z1.size)
        z2 = z2 + rng.normal(0, noise, z2.size)
    z1 = _smooth(z1, smooth)
    z2 = _smooth(z2, smooth)
    d1 = np.gradient(z1, v)
    d2 = np.gradient(z2, v)
    e = np.exp(z1)
    sigma = np.sqrt(d1 ** 2 + (e * d2) ** 2)
    theta = np.unwrap(np.arctan2(e * d2, d1))
    kappa = np.gradient(theta, v) / np.maximum(sigma, 1e-9) + np.sin(theta)
    return sigma, kappa


def mesh(tau_a, tau_b):
    """Gear-mesh kernel between two rings from their segment times:
    prod_r 4 a_r b_r / (a_r + b_r)^2  =  prod_r sech^2( log(a_r/b_r) / 2 ).
    This is the cross-correlation transmitted through a junction by a
    scale-free signal when each side plays it at its own rate (exp7 A)."""
    a = np.asarray(tau_a)
    b = np.asarray(tau_b)
    return float(np.prod(4 * a * b / (a + b) ** 2))
