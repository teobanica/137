"""Claude's screened finite-N test of Theorem E. See README.md for the windows."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from common import State, np, pi, brentq
from numpy.linalg import slogdet


def bethe(I, L, z):
    for _ in range(50):
        d = z[:, None] - z
        r = L * z + 2 * np.arctan(d).sum(1) - 2 * pi * I
        if abs(r).max() < 1e-10:
            return z
        K = 2 / (1 + d * d)
        z = z - np.linalg.solve(np.diag(L + K.sum(1)) - K, r)
    raise RuntimeError("Bethe iteration failed to converge")


def f2(I0, I1, L):
    """squared local density element, Shashi et al. subtracted determinant, coded separately in logs"""
    N = len(I0)
    x = bethe(I0, L, 2 * pi * I0 / L * 0.7)
    y = bethe(I1, L, x + 2 * pi * (I1 - I0) / L)
    X = x[:, None] - x
    Y = y[:, None] - y
    G = y[None, :] - x[:, None]
    V = np.exp((np.log(G + 1j) - np.log(x[None, :] - x[:, None] + 1j)).sum(1))
    dd = np.array(
        [
            (
                np.prod((y - x[j])) / np.prod(np.delete(x, j) - x[j])
                if N < 30
                else np.prod(np.sign(y - x[j]))
                * np.prod(np.sign(np.delete(x, j) - x[j]))
                * np.exp(np.log(abs(y - x[j])).sum() - np.log(abs(np.delete(x, j) - x[j])).sum())
            )
            for j in range(N)
        ]
    )
    K = 2 / (1 + X * X)
    p = N - 1
    U = (dd / (2 * V.imag))[:, None] * (K - K[p])
    P = (y - x).sum()
    nrm = (
        lambda z, D: slogdet(np.diag(L + (2 / (1 + D * D)).sum(1)) - 2 / (1 + D * D))[1]
        + 0.5 * np.log1p(D * D).sum()
        - np.log(abs(D + np.eye(N))).sum()
    )
    la = (
        np.log(abs(P / (2 * V[p].imag)))
        + slogdet(np.eye(N) + U)[1]
        + np.log(abs(2 * V.imag)).sum()
        + 0.5 * np.log1p(X * X).sum()
        - np.log(abs(G)).sum()
        - 0.5 * (nrm(x, X) + nrm(y, Y))
    )
    return np.exp(2 * la)


if __name__ == "__main__":
    if len(sys.argv) not in (7, 8):
        raise SystemExit("usage: fullsum.py Q M N maxph dp_factor de [time_factor]")
    Q, M, N, maxph = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    dp_f, de = float(sys.argv[5]), float(sys.argv[6])
    time_factor = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0
    if not (
        np.all(np.isfinite([Q, M, dp_f, de, time_factor]))
        and Q > 0
        and M > 1
        and 2 <= N <= 128
        and 1 <= maxph <= min(3, N)
        and 0 < dp_f < 1
        and de > 0
        and time_factor > 0
    ):
        raise SystemExit(
            "require Q>0, M>1, 2<=N<=128, 1<=maxph<=min(N,3), "
            "0<dp_factor<1, de>0 and time_factor>0"
        )
    np.seterr(divide="raise", invalid="raise", over="raise")
    g = State(Q, 200)
    u = M * g.c
    s = g.turn(u)
    pt = float(g.P(s))
    B = u * pt - float(g.E(s))
    A_, B_ = g.AB(s)
    a, b = ((A_ + B_) / 2) ** 2, ((A_ - B_) / 2) ** 2
    th = a + b - 0.5
    h_ = 1e-3
    kap = float((g.U(s + h_) - g.U(s - h_)) / (2 * h_) / g.Z(s))
    al, la = u - g.c, u + g.c
    # calligraphic Z from reference states, Richardson in 1/N
    zs = []
    for n in (100, 200, 400):
        L = n / g.n
        h = 2 * pi / L
        mm = pt / h
        lo = int(np.floor(mm))
        if lo < 2:
            raise ValueError("Too few reference sites for interpolation.")
        I0 = np.arange(n) - (n - 1) / 2
        vals = []
        for q in (lo - 1, lo, lo + 1, lo + 2):
            I1 = I0.copy()
            I1[-1] += q
            k0 = h * q
            sk = brentq(lambda x: float(g.P(x)) - k0, Q, s + 3)
            aa, bb = g.AB(sk)
            e_ = 1 + (aa * aa + bb * bb) / 2
            vals.append(np.log(f2(I0, I1, L) * L**e_))
        vals = np.array(vals)
        x = mm - lo
        # cubic interpolation at mm
        nodes = np.array([-1.0, 0, 1, 2])
        c = np.polyfit(nodes, vals, 3)
        zs.append(np.exp(np.polyval(c, x)))
    r1, r2 = 2 * zs[1] - zs[0], 2 * zs[2] - zs[1]
    Zc = r2
    B0 = Zc / (2 * pi) ** (1 + a + b)
    B1 = 2 * pi * B0 * np.sqrt(2 / kap) * al**-a * la**-b
    print(
        "Q=%g gamma=%.3f M=%g (M*=%.3f) a=%.4f b=%.4f theta=%.4f pt=%.4f B=%.4f Z=%.5f (%.5f)"
        % (Q, g.gamma, M, g.critical()[1], a, b, th, pt, B, Zc, r1)
    )
    L = N / g.n
    h = 2 * pi / L
    dp = dp_f * pt
    # O(1/N) energy offset of the reference states at pt (removes a trivial phase drift t*O(h))
    I0 = np.arange(N) - (N - 1) / 2
    x0 = bethe(I0, L, 2 * pi * I0 / L * 0.7)
    off = []
    qs = int(np.floor(pt / h)) + np.arange(-1, 3)
    if qs[0] <= 0:
        raise SystemExit("Too few sites at the turn for four-point interpolation.")
    for q in qs:
        I1 = I0.copy()
        I1[-1] += q
        y1 = bethe(I1, L, x0 + 2 * pi * (I1 - I0) / L)
        sk = brentq(lambda x: float(g.P(x)) - h * q, Q, s + 3)
        off.append((y1 @ y1 - x0 @ x0) / 2 - float(g.E(sk)))
    off = np.polyval(np.polyfit(qs * h - pt, off, 3), 0)
    print("energy offset at N=%d: %.5f" % (N, off))
    kF = pi * g.n
    Emax = u * (pt + dp) - B + 1.3 * de
    labs = []
    # The dressed-energy screen is approximate even at a fixed pair count.
    for l in range(-6 * N, 40 * N):
        k = 2 * pi * g.n * ((l - 0.5) / N - 0.5)  # bare momentum
        # dressed energy at bare momentum: P(s)+pi n = k
        smax = abs(k) + Q + 2
        sk = brentq(lambda x: float(g.P(x)) + kF - k, -smax, smax)
        en = float(g.E(sk))
        if en <= Emax:
            labs.append((l, en))
    T = np.array([1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 64, 85.0]) / al / pt * 2 * time_factor
    inp = (
        "%d %.15g %.15g %.15g %.15g %.15g %.15g %%d 2 %d %d\n"
        % (N, L, pt, u, B, dp, de, maxph, len(labs))
        + "\n".join("%d %.15g" % x for x in labs)
        + "\n%d\n" % len(T)
        + "\n".join("%.15g" % t for t in T)
    )
    if len(labs) <= N:
        raise ValueError("No exterior labels passed the dressed-energy cutoff.")

    def worker(part):
        executable = Path(__file__).with_name("fullsum").resolve()
        result = subprocess.run(
            [str(executable)], input=inp % part, text=True, capture_output=True
        )
        print(result.stderr, end="", file=sys.stderr)
        result.check_returncode()
        data = np.array([list(map(float, row.split())) for row in result.stdout.splitlines()])
        if data.shape != (3 * len(T), 2) or not np.isfinite(data).all():
            raise ArithmeticError("Incomplete or nonfinite Bethe sum")
        return data

    with ThreadPoolExecutor(max_workers=2) as pool:
        dat = sum(pool.map(worker, range(2)))
    J = (dat[:, 0] + 1j * dat[:, 1]).reshape(3, len(T))
    ell = 1 + th
    lead = np.sqrt(pi) * B1 * np.exp(1j * pi * (th / 2 - b)) * T**-ell * np.exp(-1j * off * T)
    fin = (
        np.sqrt(pi)
        * B1
        * np.exp(-1j * off * T)
        * (1j * T) ** -0.5
        * (h * la / (1 - np.exp(-1j * la * h * T))) ** b
        * (h * al / (1 - np.exp(1j * al * h * T))) ** a
    )
    if not np.all(np.isfinite([*lead, *fin])) or not np.all(np.isfinite(J)):
        raise ArithmeticError("Nonfinite reference term or sum")
    print("   t      |J|/lead(inf)   J/lead(finite N): modulus, phase/pi   2ph share  3ph share")
    Jt = J.sum(0)
    if np.any(Jt == 0) or np.any(fin == 0) or np.any(lead == 0):
        raise ArithmeticError("Zero signal or comparison denominator")
    for i, t in enumerate(T):
        q = Jt[i] / fin[i]
        print(
            "%7.2f  %9.4f    %9.4f %9.4f      %8.4f %8.4f"
            % (
                t,
                abs(Jt[i] / lead[i]),
                abs(q),
                np.angle(q) / pi,
                abs(J[1, i] / Jt[i]),
                abs(J[2, i] / Jt[i]),
            )
        )
