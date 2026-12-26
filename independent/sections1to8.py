"""Numerical checks of Sections 1-8, independent of the authors' programs."""

from common import State, np, pi, brentq
from scipy.special import gamma as G
from scipy.integrate import quad

rng = np.random.default_rng(5)


def fd(f, x, e=1e-4):
    return (f(x + e) - f(x - e)) / (2 * e)


# --- Lemma 1.2, Prop 1.3, 1.4, 6.2: derivatives by finite differences
worst = 0
for Q in (0.1, 0.4, 1.0, 3.0, 8.0):
    g = State(Q)
    for s in (Q * 0.3, Q + 0.05, Q + 0.7, Q + 4):
        rp, rm = g.Rp(s), g.Rm(s)
        A, B = g.AB(s)
        checks = [
            (fd(lambda q: State(q, 250).Z(s), Q), g.d * (rp + rm)),
            (fd(g.Z, s), g.d * (rm - rp)),
            (fd(lambda q: State(q, 250).W(s), Q), -g.c * fd(g.Z, s)),
            (fd(lambda q: State(q, 250).P(s), Q), (g.P(s) - g.W(s)) / g.c),
            (fd(lambda q: State(q, 250).c, Q), 1 - 4 * g.c * g.r),
            (fd(lambda q: State(q, 250).n, Q), g.K / pi),
            (g.n / g.c, g.K / pi),
            (fd(lambda q: State(q, 250).AB(s)[0], Q), rp + rm - 2 * g.r * A),
            (fd(lambda q: State(q, 250).AB(s)[1], Q), rp - rm + 2 * g.r * B),
            (g.d / 2 + 1 / (2 * g.d) + g.F(Q, s), (A + B) / 2),
            (g.d / 2 - 1 / (2 * g.d) + g.F(-Q, s), -(A - B) / 2),
        ]
        worst = max(worst, max(abs(a - b) / (1 + abs(b)) for a, b in checks))
assert worst < 1e-7
print("Sections 1, 6 identities, worst relative error %.1e" % worst)

# --- inequalities on a grid
mins = dict(speed=9, ratio=9, mach=9, G=9, rprime=9, suff=9)
Qs = np.geomspace(0.004, 60, 60)
last = None
for Q in Qs:
    g = State(Q)
    L = 2 * Q
    p0 = 2 * g.c * g.r
    al = 1 - 2 * p0
    e = 1e-4 * Q
    rpr = (State(Q + e, len(g.t)).r - State(Q - e, len(g.t)).r) / (4 * e)
    mins["rprime"] = min(mins["rprime"], np.exp(-L) - rpr / g.r**2)
    if L >= 0.3:
        assert rpr < 0
    for w in np.geomspace(1e-2, 60, 40):
        s = Q + w
        rp, rm = g.Rp(s), g.Rm(s)
        A, B = g.AB(s)
        u = g.U(s)
        m0 = (u / g.c + 1) / 2
        pm = 2 * g.c * rm / A
        mins["speed"] = min(mins["speed"], (pm - p0 * (2 - m0)) / p0 / (m0 - 1))
        mins["ratio"] = min(mins["ratio"], (p0 - pm) / p0)
        mins["mach"] = min(mins["mach"], (m0 * pm + al * (m0 - 1) - p0) / (m0 - 1))
        C, D = (A + B) / 2, (A - B) / 2
        mins["G"] = min(mins["G"], (C + D * rm / rp - rm / g.r))
    w, M = g.critical()
    s = Q + w
    rp, rm = g.Rp(s), g.Rm(s)
    A, B = g.AB(s)
    mins["suff"] = min(mins["suff"], (1 + M) * B * (rp + rm) / (2 * g.r * (A * A - B * B)))
    now = (w, M, g.n * g.c * M)
    if last:
        assert now[0] < last[0] and now[1] < last[1] and now[2] > last[2]
    last = now
assert mins["suff"] > 1 and min(mins.values()) > 0
print("smallest slacks (all must be positive; suff must exceed 1):")
print({k: float("%.4g" % v) for k, v in mins.items()})
print("w*, M*, J* monotone on the grid; w* at Q=60: %.6f" % last[0])

# --- asymptotics
for Q in (50, 100):
    g = State(Q, 30 * Q)
    w, M = g.critical()
    sg = np.sqrt(g.gamma)
    print(
        "weak  Q=%d  (M*-1)/sqrt(gamma)=%.7f  next=%.6f (0.145132)"
        % (Q, (M - 1) / sg, ((M - 1) / sg - 0.59151606) / sg)
    )
for Q in (1e-3, 1e-4):
    g = State(Q)
    w, M = g.critical()
    print(
        "strong Q=%g next=%.5f (%.5f)"
        % (Q, (pi**2 * M / g.gamma**1.5 - 1) * g.gamma, 7.5 + pi**2 / 6)
    )

# --- hole threshold
q0 = brentq(lambda q: (lambda g: g.Z(0.0) ** 2 / g.K + g.K - 3)(State(q)), 0.1, 2)
print("Q0 = %.7f gamma0 = %.7f" % (q0, State(q0).gamma))


# --- drop at the transition for large current, Theorem 5.4
def drop(Q):
    g = State(Q)
    w, M = g.critical()
    J = g.n * g.c * M
    u = g.c * M
    q = brentq(lambda x: (lambda h: h.n * h.c - J)(State(x)), Q, 3 * Q + 3)
    h = State(q)
    mu = quad(lambda x: State(x).c, Q, q, epsabs=1e-10)[0]
    return J, u * u / 2 - h.c**2 / 2 - mu


for Q in (0.002, 0.01):
    J, D = drop(Q)
    print("small J: D*2pi^4J^2 = %.5f" % (D * 2 * pi**4 * J * J))
for Q in (20, 80):
    J, D = drop(Q)
    print("large J: D = %.5f (0.23326)" % D)

# --- profile coefficients: brute-force integral over the two-sided law
for Q, M in ((1, 1.2), (1, 1.9), (1, 4), (0.3, 3), (5, 1.6)):
    g = State(Q)
    A, B = g.AB(g.turn(M * g.c))
    a, b = ((A + B) / 2) ** 2, ((A - B) / 2) ** 2
    th = a + b - 0.5
    mu = 0.5 - th
    h = 1e-3

    def I(D, l=1.0):
        sa, sb = np.sin(pi * a), np.sin(pi * b)
        if D < 0:
            return (
                2
                * quad(
                    lambda x: sa * (x * x - D) ** -mu,
                    0,
                    l,
                    points=[np.sqrt(-D)],
                    epsabs=1e-13,
                    limit=400,
                )[0]
            )
        r = np.sqrt(D)
        inn = 2 * sb * D**th * 0.5 * G(0.5) * G(1 - mu) / G(1.5 - mu)
        out = (
            2
            * sa
            * quad(
                lambda y: (y + 2 * r) ** -mu,
                0,
                l - r,
                weight="alg",
                wvar=(-mu, 0),
                epsabs=1e-13,
                limit=400,
            )[0]
        )
        return inn + out

    base = np.sin(pi * a) / th
    rho = np.cos(pi * b) / np.sin(pi * a)
    cm = np.sin(pi * a) * np.sqrt(pi) * G(-th) / G(0.5 - th)
    r1 = (I(-h) - base) / h**th / cm
    r2 = (I(h) - base) / h**th / cm
    print(
        "Q=%g M=%g theta=%.4f  left %.4f (1)  right/left %.4f (%.4f)"
        % (Q, M, th, r1, r2 / r1, rho)
    )
