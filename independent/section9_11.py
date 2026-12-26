"""Independent numerical tests of the key estimates of Sections 9 and 11."""

from common import State, np, pi, brentq
from fullsum import bethe, f2
from numpy.linalg import slogdet

rng = np.random.default_rng(11)


def excited(N, J):  # J in labels 1..N ground
    return np.sort(np.asarray(J, float)) - (N + 1) / 2


print("--- Lemma 11.2: E_ex = Lambda(e)+O(1/N), E_ex >= c0 D")
for Q in (0.5, 2.0):
    g = State(Q, 200)
    kF = pi * g.n
    worstratio = 9

    def e(k):  # bare momentum k
        smax = abs(k) + Q + 3
        return float(g.E(brentq(lambda x: float(g.P(x)) + kF - k, -smax, smax)))

    for trial in range(4):
        m = rng.integers(2, 6)
        hol = np.sort(rng.uniform(0.02, 0.98, m))
        par = np.where(rng.random(m) < 0.5, 1 + rng.exponential(0.5, m), -rng.exponential(0.5, m))
        row = []
        for N in (50, 100, 200, 400):
            L = N / g.n
            I = set(range(1, N + 1))
            H = set(int(v) for v in np.ceil(hol * N))
            Pp = []
            for q in par:
                l = int(np.ceil(q * N))
                l = max(l, N + 1) if q > 1 else min(l, 0)
                while l in Pp:
                    l += 1 if q > 1 else -1
                Pp.append(l)
            while len(H) < m:
                H.add(int(rng.integers(1, N + 1)))
            J = sorted((I - H) | set(Pp))
            I0 = excited(N, range(1, N + 1))
            I1 = excited(N, J)
            x = bethe(I0, L, 2 * pi * I0 / L * 0.7)
            y = bethe(I1, L, 2 * pi * I1 / L * 0.9)
            Eex = (y @ y - x @ x) / 2
            b = lambda l: 2 * pi / L * (l - (N + 1) / 2)
            lin = sum(e(b(l)) for l in Pp) - sum(e(b(l)) for l in H)
            D = (sum(b(l) ** 2 for l in Pp) - sum(b(l) ** 2 for l in H)) / 2
            worstratio = min(worstratio, Eex / D)
            row.append(N * (Eex - lin))
        print("  Q=%g pairs=%d  N*(E_ex-Lambda(e)) for N=50..400:" % (Q, m), np.round(row, 4))
    assert worstratio >= (1 + 2 * g.n) ** -2
    print("  smallest E_ex/D = %.3f, c0 = %.3f" % (worstratio, (1 + 2 * g.n) ** -2))
    # many pairs: an O(sqrt N) cloud at the edges
    for N in (100, 400):
        m = int(np.sqrt(N) / 2)
        L = N / g.n
        J = list(range(1, N + 1 - m)) + list(range(N + 1 + m, N + 1 + 2 * m))
        I0 = excited(N, range(1, N + 1))
        I1 = excited(N, J)
        x = bethe(I0, L, 2 * pi * I0 / L * 0.7)
        y = bethe(I1, L, 2 * pi * I1 / L * 0.9)
        b = lambda l: 2 * pi / L * (l - (N + 1) / 2)
        lin = sum(e(b(l)) for l in J[N - m :]) - sum(e(b(l)) for l in range(N + 1 - m, N + 1))
        print(
            "  cloud with %d pairs, N=%d: N*(E_ex-Lambda(e)) = %.4f"
            % (m, N, N * ((y @ y - x @ x) / 2 - lin))
        )

print("--- Lemma 11.4: Gram sums at large N")


def gram(N, g, F, nu=None, smooth=0.0):
    ext = int(0.8 * N)
    sites = np.arange(1 - ext, N + ext + 1)
    xs = (sites - 0.5) / N
    xi = (np.arange(1, N + 1) - 0.5) / N
    gg = g(xi)[:, None]
    off = sites[None, :] - np.arange(1, N + 1)[:, None]
    A = np.where(
        off + gg == 0, (-1.0) ** off, np.sin(pi * gg) / (pi * (off + gg) + (off + gg == 0))
    ) + smooth / N * np.cos(xi[:, None] + 2 * xs)
    f = np.exp(1j * F(xs) + (nu(xs) if nu else 0))
    ins = (sites >= 1) & (sites <= N)
    s, l = slogdet((A * f) @ A.T)
    return s * np.exp(l - (1j * F(xs[ins]) + (nu(xs[ins]) if nu else 0)).sum())


g0 = lambda x: 0.35 + 0.3 * x * x
gi = lambda x: g0(x) + 0.25j * np.cos(2 * x)
ph = lambda T: (lambda x: T * ((x - 1) * (x - 0.1) * 0.9 + 0.13 * np.sin(3 * x)))
for T in (0, 1, 10, 100, 400):
    a = [abs(gram(N, g0, ph(T), smooth=0.4)) for N in (300, 900)]
    b = [abs(gram(N, gi, ph(T), smooth=0.4)) for N in (300, 900)]
    print("  Lip ~ %4d  real g: |sum| = %.4f %.4f    complex g: %.4f %.4f" % (T, *a, *b))
for rho in (0.2, 0.05, 0.02):
    nu = lambda x: np.where(
        np.minimum(abs(x), abs(x - 1)) <= rho, np.minimum(abs(x), abs(x - 1)) / rho, 0
    ) * np.where((x > 0) & (x < 1), -1, 1)
    print(
        "  strip rho=%g: sum with exp(S/rho) = %.4f %.4f"
        % (rho, *[abs(gram(N, g0, ph(0), nu, 0.4)) for N in (300, 900)])
    )

print("--- Theorem 9.3 and Corollary 9.6")


def parts(n, top=None):
    if n == 0:
        yield ()
        return
    for i in range(min(n, top or n), 0, -1):
        for t in parts(n - i, i):
            yield (i,) + t


def logschur(p, z):
    s = 0
    for i, r in enumerate(p):
        for j in range(r):
            s += np.log(abs(z + j - i)) - np.log(r - j + sum(q > j for q in p[i + 1 :]))
    return s


def hooks(p):
    conj = [sum(q > j for q in p) for j in range(p[0])] if p else []
    return [p[i] - i + conj[i] - i - 1 for i in range(len(p)) if p[i] > i]


def shifts(x, y):  # g at first and last ground roots
    return [float((np.arctan(v - x) - np.arctan(v - y)).sum() / pi) for v in (x[0], x[-1])]


def weight(N, L, H, pr, pl):
    J = np.arange(1, N + 1.0)
    J[-1] = H
    for i, r in enumerate(pr):
        J[N - 2 - i] += r
    for i, r in enumerate(pl):
        J[i] -= r
    I0 = np.arange(1, N + 1) - (N + 1) / 2
    I1 = J - (N + 1) / 2
    x = bethe(I0, L, 2 * pi * I0 / L * 0.7)
    y = bethe(I1, L, x + 2 * pi * (I1 - I0) / L)
    return np.log(f2(I0, I1, L)), shifts(x, y)


def rpart(l):
    p = []
    while l > 0:
        r = int(rng.integers(1, l + 1))
        p.append(r)
        l -= r
    return tuple(sorted(p, reverse=True))


g = State(0.7, 200)
ref = {}
for N in (100, 200, 400):
    L = N / g.n
    h = 2 * pi / L
    H = 2 * N
    w0, s0 = weight(N, L, H, (), ())
    om0 = (s0[1] - 1) ** 2 + s0[0] ** 2
    worst = 0
    for _ in range(25):
        lp, lm = rng.integers(0, N // 8, 2)
        pr, pl = rpart(int(lp)), rpart(int(lm))
        w, s = weight(N, L, H, pr, pl)
        om = (s[1] - 1) ** 2 + s[0] ** 2
        err = (w - om * np.log(h) - 2 * logschur(pr, s[1] - 1) - 2 * logschur(pl, -s[0])) - (
            w0 - om0 * np.log(h)
        )
        EE = h * np.log(1 / h) + sum(
            h * d * np.log(np.e / (h * d)) for d in hooks(pr) + hooks(pl)
        )
        worst = max(worst, abs(err) / EE)
    print(
        "  N=%d: largest |log error|/E over 25 random pairs of large partitions = %.3f"
        % (N, worst)
    )
g = State(0.7, 200)
for N in (60, 120, 240):
    L = N / g.n
    h = 2 * pi / L
    H = 2 * N
    w0, s0 = weight(N, L, H, (), ())
    sk = brentq(lambda x: float(g.P(x)) - h * N, g.Q, 30)
    A, B = g.AB(sk)
    a, b = ((A + B) / 2) ** 2, ((A - B) / 2) ** 2
    out = []
    from scipy.special import gammaln

    wd = lambda d, l: np.exp(gammaln(d + l) - gammaln(d) - gammaln(l + 1))
    for lp, lm in ((3, 0), (0, 5), (4, 3), (7, 0), (0, 7)):
        S = sum(np.exp(weight(N, L, H, p, q)[0] - w0) for p in parts(lp) for q in parts(lm))
        out.append(S / (wd(a, lp) * wd(b, lm)))
    print("  N=%d level sums / binomial weights:" % N, np.round(out, 4))
