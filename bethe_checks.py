"""Finite-volume checks for particle density form factors. Run python3 bethe_checks.py.

The Bethe equations here use scattering parameter 1. The input Q fixes the
density n for every system size. The total momentum is always 2*pi*m/L
with m/N fixed, including for descendants. Squared local matrix elements
are used throughout. These numerical tests do not address convergence of
the full dynamical structure factor.
"""
import spectrum  # sets single-threaded BLAS before importing NumPy
import numpy as np
from math import pi, log, exp
from numpy.testing import assert_allclose
from scipy.linalg import solve, eigvalsh
from scipy.optimize import brentq


def kernel(x):
    return 2. / (1. + x*x)


def gaudin(x, L):
    K = kernel(x[:, None] - x)
    return np.diag(L + K.sum(axis=1)) - K


def roots(numbers, L, initial):
    x = initial.copy()
    for _ in range(20):
        r = L*x + 2*np.arctan(x[:, None] - x).sum(axis=1) - 2*pi*numbers
        if max(abs(r)) < 1.e-10:
            return x
        x -= solve(gaudin(x, L), r, assume_a='pos')
    raise RuntimeError("Newton iteration failed")


def logabsdet(A):
    sign, value = np.linalg.slogdet(A)
    assert sign and np.isfinite(value)
    return value


def matrix_element(x, y, L, primary):
    """Shashi et al., arXiv:1010.2268, (50)-(54),(59), versus a rank lift."""
    N = x.size
    gap = y[None, :] - x[:, None]
    dx = x[None, :] - x[:, None]
    dy = y[None, :] - y[:, None]
    K = kernel(dx)
    P = sum(y-x)
    V = np.prod((gap+1j)/(dx+1j), axis=1)
    # Exact rational residues, signed for descendants.
    d = np.prod(gap/(dx+np.eye(N)), axis=1)
    h = K@d
    assert_allclose(d.sum(), P, rtol=2e-10)
    assert_allclose(-2*V.imag, h, rtol=2e-10)
    assert min(h) > 0
    # The reference root in the subtracted kernel can be chosen freely.
    ratios = []
    for p in (0, N-1):
        U = (d/(2*V.imag))[:, None] * (K-K[p])
        ratios.append(logabsdet(np.eye(N)+U)-log(abs(2*V[p].imag)))
    lift = np.eye(N)-(d/h)[:, None]*(K-1.)
    lifted = logabsdet(lift)-log(P)
    assert_allclose(ratios, lifted, rtol=0, atol=2e-10)
    if primary:
        assert np.all(x < y) and np.all(y[:-1] < x[1:]) and min(d) > 0
        w = np.sqrt(d/h)
        spec = eigvalsh(w[:, None]*K*w)
        assert_allclose(spec[-1], 1., atol=1e-12, rtol=0.)
        assert min(spec) > -1e-12 and spec[-2] < 1.-K.min()/K.max()+1e-12
        perron = log(P/(h@d)) + sum(np.log1p(-spec[:-1]))
        assert_allclose(perron, lifted, rtol=0, atol=2e-10)

    # Direct logarithm of the normalized finite-volume expression.
    def lognorm(z, dz):
        return logabsdet(gaudin(z, L)) + .5*np.log1p(dz**2).sum() \
            - np.log(np.abs(dz+np.eye(N))).sum()

    direct = log(P) + ratios[0] + np.log(abs(2*V.imag)).sum() \
        + .5*np.log1p(dx**2).sum() - np.log(abs(gap)).sum() \
        - .5*(lognorm(x, dx) + lognorm(y, dy))
    # Reorganized expression with a Cauchy determinant and the counting shift.
    f = (np.arctan(-dx)-np.arctan(-gap)).sum(axis=1)/pi
    assert min(f) > 0 and max(f) < 1
    smooth = -.25*(np.log1p(dx**2)+np.log1p(dy**2)-2*np.log1p(gap**2)).sum()
    factored = log(P) + lifted + smooth + logabsdet(1/gap) \
        + np.log(2*np.sin(pi*f)).sum() \
        - .5*(logabsdet(gaudin(x, L))+logabsdet(gaudin(y, L)))
    assert_allclose(direct, factored, rtol=0, atol=2e-8)
    return exp(2*direct), f, exp(lifted)


def schur(part, power):
    # Schur polynomial at the specialization p_k = power (hook-content formula).
    ans = 1.
    for i, size in enumerate(part):
        for j in range(size):
            hook = size-j + sum(row > j for row in part[i+1:])
            ans *= (power + j-i)/hook
    return ans


def run(Q, fraction):
    gas = spectrum.Gas(Q, 160)
    n = gas.n
    p = 2*pi*n*fraction
    s = brentq(lambda z: gas.momentum_energy(z)[0]-p, Q, Q+p+1)
    A, B = gas.charges(s)
    C, D = (A+B)/2, (A-B)/2
    power = 1+C*C+D*D
    # Left and right Young diagrams. Include both paths at level 2.
    diagrams = [((), ()), ((1,), ()), ((), (1,)), ((), (2,)),
                ((), (1, 1)), ((1,), (1,)), ((2,), ()), ((1,1), ())]
    targets = np.array([(schur(left, -D)*schur(right, -C))**2
                        for left, right in diagrams])
    assert_allclose(sum(targets[6:]), D*D*(1+D*D)/2, atol=1e-14)
    assert_allclose(sum(targets[3:5]), C*C*(1+C*C)/2, atol=1e-14)
    print(f"Q={Q:g} n={n:.9g} m/N={fraction:g} p={p:.9g} s={s:.9g}")
    print(f"F(-Q)={D:.9g} F(Q)={1-C:.9g} squared exponent={power:.9g}")
    print("   N   L^power |F|^2     |Theta|       shift error     max ratio error")
    scaled, shifts, errors = [], [], []
    for N in (40, 80, 160, 320):
        L, m = N/n, int(N*fraction)
        assert m == N*fraction
        numbers = np.arange(N) - (N-1)/2
        x = roots(numbers, L, Q*2*numbers/N)
        values = []
        for left, right in diagrams:
            quantum = numbers.copy()
            quantum[:len(left)] -= np.asarray(left)
            quantum[N-1-len(right):N-1] += np.asarray(right[::-1])
            quantum[-1] += m + sum(left) - sum(right)
            assert min(np.diff(quantum)) >= 1
            y = roots(quantum, L, x+2*pi*(quantum-numbers)/L)
            assert_allclose(sum(y-x), p, atol=1e-10, rtol=0.)
            value, shift, theta = matrix_element(x, y, L, not (left or right))
            if not (left or right):
                shifts.append(max(abs(shift[0]-D), abs(shift[-1]-(1-C))))
                primary_theta = theta
            values.append(value)
        scaled.append(values[0]*L**power)
        ratios = np.array(values)/values[0]
        errors.append(max(abs(ratios/targets-1)))
        print(f"{N:4d}   {scaled[-1]:13.9g}   {primary_theta:11.8g}    "
              f"{shifts[-1]:12.5g}       {errors[-1]:11.5g}")
    print("Squared ratios at N=320 and limiting hook-content weights")
    for diagram, ratio, target in zip(diagrams[1:], ratios[1:], targets[1:]):
        print(f"{str(diagram):18s} {ratio:13.8g}   {target:13.8g}")
    print("Relative changes in scaled primary on doubling N:",
          " ".join(f"{z:.4g}" for z in np.abs(np.diff(scaled)/scaled[:-1])))
    assert shifts[-1] < shifts[0]/4 and errors[-1] < errors[0]/3
    assert abs(scaled[-1]/scaled[-2]-1) < .02
    assert errors[-1] < .1


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so assertions are active")
    run(1., 1.)
    run(.5, .5)
