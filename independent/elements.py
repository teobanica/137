"""Density matrix element from the coordinate wave function for N=2,3 (no determinant formula), versus the
subtracted determinant f2 in fullsum.py."""

from common import np, pi, roots_legendre
from fullsum import bethe, f2
from itertools import permutations


def psi(z, X):  # X: array (..., N) ordered x1<=...<=xN, c=1 (g=1, m=1)
    N = len(z)
    out = 0
    for P in permutations(range(N)):
        y = z[list(P)]
        amp = 1
        for j in range(N):
            for k in range(j + 1, N):
                amp = amp * (1 + 1j / (y[j] - y[k]))
        out = out + amp * np.exp(1j * (X @ y))
    return out


def test(I0, I1, L, m=60):
    N = len(I0)
    x = bethe(I0, L, 2 * pi * I0 / L * 0.7)
    y = bethe(I1, L, x + 2 * pi * (I1 - I0) / L)
    t, w = roots_legendre(m)
    t = (t + 1) / 2
    w = w / 2
    # by translation put one particle at 0: element = N * int over the others in ordered sector (all symmetric)
    if N == 2:
        X = L * t[:, None]
        W = L * w
    else:
        a, b = np.meshgrid(t, t, indexing="ij")
        X = np.stack([L * a * b, L * a], -1).reshape(-1, 2)
        W = (L * L * w[:, None] * w * a).ravel() * 2
    X = np.concatenate([np.zeros((len(X), 1)), X], 1)
    fx, fy = psi(x, X), psi(y, X)
    per = [
        abs(
            psi(z, np.r_[0, np.full(N - 1, L / 3) * np.arange(1, N) / N])
            - psi(z, np.r_[np.full(N - 1, L / 3) * np.arange(1, N) / N, L])
        )
        for z in (x, y)
    ]
    # <y|rho(0)|x> = N int psi_y^* psi_x (one at 0); norms: L int |psi|^2 (one at 0)
    amp = N * (W * fy.conj() * fx).sum()
    nx, ny = L * (W * abs(fx) ** 2).sum(), L * (W * abs(fy) ** 2).sum()
    return abs(amp) ** 2 / (nx * ny), f2(I0, I1, L), max(per)


for I0, I1, L in [
    ((-0.5, 0.5), (-0.5, 2.5), 3.0),
    ((-0.5, 0.5), (-1.5, 3.5), 5.0),
    ((-1, 0, 1), (-1, 0, 4), 4.0),
    ((-1, 0, 1), (-2, 1, 3), 6.0),
    ((-1, 0, 1), (-3, 1, 5), 9.0),
]:
    coordinate, determinant, defect = test(np.array(I0, float), np.array(I1, float), L)
    if not np.isfinite([coordinate, determinant, defect]).all() or coordinate <= 0:
        raise ArithmeticError("Invalid norm or density matrix element")
    np.testing.assert_allclose(coordinate, determinant, rtol=1e-10, atol=0.0)
    if defect > 1e-9:
        raise AssertionError(f"Periodicity defect {defect}")
    print(
        I0,
        I1,
        L,
        "coordinate %.12g  determinant %.12g  periodicity defect %.1e"
        % (coordinate, determinant, defect),
    )
