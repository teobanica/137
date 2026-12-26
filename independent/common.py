"""Independent helpers: Lieb-Liniger gas on [-Q,Q], hbar=m=g=1. Nothing imported from the authors' code."""

import os

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_legendre

pi = np.pi


class State:
    """Nystrom solution; everything evaluated from the integral equations directly."""

    def __init__(s, Q, m=None):
        s.Q = Q
        m = m or max(120, int(20 * Q + 60))
        x, w = roots_legendre(m)
        s.t, s.w = Q * x, Q * w
        k = lambda a: 1 / (pi * (1 + a * a))
        s.k = k
        s.M = np.eye(m) - k(s.t[:, None] - s.t) * s.w
        s._dressed = {}
        s.z = np.linalg.solve(s.M, np.ones(m))
        s.v = np.linalg.solve(s.M, s.t)
        s.n = (s.w @ s.z) / (2 * pi)
        s.d = s.Z(Q)
        s.c = s.W(Q) / s.d
        s.K = s.d**2
        s.gamma = 1 / s.n
        s.colp = np.linalg.solve(s.M, k(s.t - Q))
        s.r = k(2 * Q) + (k(-Q - s.t) * s.w) @ s.colp

    def ext(s, src, sol, x):
        x = np.asarray(x, float)
        return src(x) + (s.k(x[..., None] - s.t) * s.w) @ sol

    def Z(s, x):
        return s.ext(lambda y: np.ones_like(y), s.z, x)

    def W(s, x):
        return s.ext(lambda y: y, s.v, x)

    def U(s, x):
        return s.W(x) / s.Z(x)

    def Rp(s, x):
        return s.ext(lambda y: s.k(y - s.Q), s.colp, x)

    def Rm(s, x):
        return s.ext(lambda y: s.k(y + s.Q), s.colp[::-1], x)

    def F(s, x, t):
        g = lambda y: np.arctan(y - t) / pi
        # Reuse the two endpoint solutions as the observation point x varies.
        if t not in s._dressed:
            s._dressed[t] = np.linalg.solve(s.M, g(s.t))
        return s.ext(g, s._dressed[t], x)

    def P(s, x):
        x = np.asarray(x, float)
        return x - s.Q + ((np.arctan(x[..., None] - s.t) - np.arctan(s.Q - s.t)) * s.w) @ s.z / pi

    def E(s, x):
        x = np.asarray(x, float)
        return (x * x - s.Q**2) / 2 + (
            (np.arctan(x[..., None] - s.t) - np.arctan(s.Q - s.t)) * s.w
        ) @ s.v / pi

    def AB(s, x):
        return s.Z(x) / s.d, s.d * (1 - s.F(x, s.Q) - s.F(x, -s.Q))

    def turn(s, u):
        return brentq(lambda x: s.U(x) - u, s.Q, 3 * u + 3 * s.Q + 5)

    def critical(s):
        f = lambda w: sum(q * q for q in s.AB(s.Q + w)) - 1
        w = brentq(f, 1e-6, 20 + 5 / np.sqrt(s.Q))
        return w, s.U(s.Q + w) / s.c
