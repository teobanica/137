"""Finite determinant checks. Run python3 gram_checks.py in this directory.

Enumeration and the bordered determinant use ordinary transposes, even for
complex shifts. Absolute weights use adjoints. The second test starts with
solutions of the finite Bethe equations and compares the regular matrix
with the subtracted density determinant. No limiting estimate is tested.
"""
from itertools import combinations
from math import pi, sqrt

from bethe_checks import gaudin, kernel, matrix_element, roots
import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import brentq


def sine_quotient(offset, shift):
    """sin(pi*shift)/(pi*(offset+shift)) with the resonant values filled in."""
    z = offset + shift
    integer = (z.imag == 0) & (z.real == np.rint(z.real))
    return (-1.)**offset * np.where(integer, z == 0, np.sinc(z))


def enumerate_sets(A, f, inside):
    N, m = A.shape
    total, absolute, marked = 0j, 0., np.zeros(m, dtype=complex)
    for indices in combinations(range(m), N):
        chosen = np.zeros(m, dtype=bool)
        chosen[list(indices)] = True
        weight = np.linalg.det(A[:, chosen])**2
        term = weight * f[chosen].prod() / f[inside].prod()
        total += term
        absolute += abs(term)
        marked[chosen ^ inside] += term
    return total, absolute, marked


def gram_test(N, shift, smooth, rng):
    labels = np.arange(1, N+1)
    sites = np.arange(-1, N+3)
    inside = (1 <= sites) & (sites <= N)
    x = (sites - .5)/N
    d = np.minimum(abs(x), abs(x-1))
    phase = rng.normal() + rng.normal()*x + rng.normal()*np.sin(2*pi*x)
    tilt = np.where(d < .24, d/.24, 0.) * np.where(inside, -1., 1.)
    f = np.exp(1j*phase + tilt)
    A = sine_quotient(sites-labels[:, None], shift[:, None])
    if smooth:
        a, b = rng.normal(size=2) + 1j*rng.normal(size=2)
        A = A + .05/N * (a + b*np.sin(x[inside, None] + 2*x))
    total, absolute, marked = enumerate_sets(A, f, inside)
    direct = np.linalg.det((A*f) @ A.T) / f[inside].prod()
    positive = np.linalg.det((A*abs(f)) @ A.conj().T) / abs(f[inside]).prod()
    assert_allclose([direct, positive], [total, absolute], atol=2e-11, rtol=2e-11)

    E = A@A.T - np.eye(N)
    P = np.diag(inside.astype(float))
    H = A.T@A - P
    Q = A.T@E
    W = H - A.T@E@A
    assert_allclose(W, 2*H-H@P-P@H-H@H, atol=1e-12)
    U = np.block([[E, -Q.T], [Q, W]])
    R = (f-1)/np.where(inside, f, 1.)
    D = np.r_[np.ones(N), R]
    Y = D[:, None]*U
    block = np.eye(len(D)) + Y
    assert_allclose(np.linalg.det(block), total, atol=2e-11, rtol=2e-11)
    # No inverse of the block is used, including for coincident rows.
    for k in range(len(sites)):
        j = N+k
        border = np.block([[block, sqrt(N)*Y[:, j:j+1]],
                           [sqrt(N)*U[j:j+1, :], N*U[j:j+1, j:j+1]]])
        sign = -1 if inside[k] else 1
        target = sign*N*f[k]**(-sign)*marked[k]
        assert_allclose(np.linalg.det(border), target, atol=2e-10, rtol=2e-10)
    return N, len(sites)-N


def counting_derivative(points, z, length):
    return (length+kernel(points[:, None]-z).sum(axis=1))/(2*pi*z.size)


def regular_density(x, y, length, moves):
    """Squared amplitude using the regular matrix, including a common root."""
    N = len(x)
    xx, xy, yy = x-x[:, None], y-x[:, None], y-y[:, None]
    g = (np.arctan(xy)-np.arctan(xx)).sum(axis=1)/pi
    radius = np.exp(.5*(np.log1p(xy**2)-np.log1p(xx**2)).sum(axis=1))
    offset = np.arange(N)+moves-np.arange(N)[:, None]
    dx = counting_derivative(x, x, length)
    dy = counting_derivative(y, y, length)
    dz = counting_derivative(x, y, length)
    # Replace sin(pi*g)/(y-x) at a common root by pi*N*xi_y'(x)*sine_quotient.
    close = abs(xy) < 1e-12
    numerator = np.sin(pi*g[:, None])
    ratio = np.divide(numerator, xy, out=np.zeros_like(xy), where=~close)
    removable = pi*N*dz[:, None]*sine_quotient(offset, g[:, None])
    ratio[close] = removable[close]
    A = ((ratio-np.cos(pi*g[:, None]))/(1+xy**2) + .5/radius[:, None])
    A /= pi*N*np.sqrt(dz[:, None]*dy)
    Gx = np.linalg.det(gaudin(x, length)/(2*pi*N*dx))
    Gy = np.linalg.det(gaudin(y, length)/(2*pi*N*dy))
    smooth = np.exp(-.5*(np.log1p(xx**2)+np.log1p(yy**2)-2*np.log1p(xy**2)).sum())
    return smooth*(dz/dx).prod()*np.linalg.det(A)**2/(Gx*Gy), close.sum()


def subtracted_density(x, y, length):
    """Absolute version of the subtracted determinant for signed shifts."""
    N = len(x)
    xx, xy, yy = x-x[:, None], y-x[:, None], y-y[:, None]
    v = 2*np.prod((xy+1j)/(xx+1j), axis=1).imag
    residues = np.prod(xy/(xx+np.eye(N)), axis=1)
    K = kernel(xx)
    p = np.argmax(abs(v))
    U = (residues/v)[:, None]*(K-K[p])
    assert np.any(v > 0)  # Some shifts lie outside the primary interval.

    def lognorm(z, dz):
        return (np.linalg.slogdet(gaudin(z, length))[1]
                + .5*np.log1p(dz**2).sum() - np.log(abs(dz+np.eye(N))).sum())

    log_amplitude = (np.log(abs(sum(y-x)/v[p])) + np.linalg.slogdet(np.eye(N)+U)[1]
                     + np.log(abs(v)).sum() + .5*np.log1p(xx**2).sum()
                     - np.log(abs(xy)).sum() - .5*(lognorm(x, xx)+lognorm(y, yy)))
    return np.exp(2*log_amplitude)


def common_root_test(N):
    """Tune the density to a common root with g=1 at positive momentum."""
    j = (N-1)//2
    labels = np.arange(N) - (N-1)/2
    moves = np.zeros(N, dtype=int)
    moves[-3:] = [N, 2*N, 3*N]

    def state(density):
        length = N/density
        x = roots(labels, length, 2*pi*labels/length)
        y = roots(labels+moves, length, x+2*pi*moves/length)
        return x, y, length

    def gap(density):
        x, y, _ = state(density)
        return y[j-1]-x[j]

    density = brentq(gap, .1, .7, xtol=1.e-14)
    value, common = regular_density(*state(density), moves)
    assert common == 1 and value > 0
    # The original formula is singular here. Interpolate it symmetrically
    # from four nearby densities, eliminating the quadratic term.
    def near(offset):
        return subtracted_density(*state(density+offset*1.e-4))

    extrapolated = (4*(near(-1)+near(1))-near(-2)-near(2))/6
    assert_allclose(value, extrapolated, rtol=2e-8, atol=0.)


def density_tests():
    cases, resonances = 0, 0
    for N in (5, 8, 11, 16):
        for density in (.25, .7):
            length = N/density
            labels = np.arange(N) - (N-1)/2
            x = roots(labels, length, 2*pi*labels/length)
            for shifts in ((N,), (1, N-1), (2, N+1)):
                moves = np.zeros(N, dtype=int)
                moves[-len(shifts):] = shifts
                y = roots(labels+moves, length, x+2*pi*moves/length)
                value, common = regular_density(x, y, length, moves)
                reference, _, _ = matrix_element(x, y, length, len(shifts) == 1)
                assert common == 0 and reference > 0
                assert_allclose(value, reference, rtol=2e-9, atol=0.)
                cases += 1
            # Signed residues and shifts through an integer occur here.
            for positions, shifts in [([0, -1], [-3, 4]), ([-3, -2, -1], [N, 2*N, 3*N])]:
                moves = np.zeros(N, dtype=int)
                moves[positions] = shifts
                y = roots(labels+moves, length, x+2*pi*moves/length)
                value, common = regular_density(x, y, length, moves)
                reference = subtracted_density(x, y, length)
                assert common == 0 and reference > 0
                assert_allclose(value, reference, rtol=2e-9, atol=0.)
                cases += 1
        common_root_test(N)
        resonances += 1
    print(f"Regular matrix: {cases} density comparisons, {resonances} common-root limits.")


def moment_test():
    """Recover a state-dependent determinant by two finite Fourier sums.

    A trigonometric polynomial matrix keeps the two Fourier bandwidths
    finite. This checks the phase signs without a truncation tolerance.
    """
    N = 3
    labels = np.arange(1, N+1)
    sites = np.arange(-1, N+3)
    inside = (1 <= sites) & (sites <= N)
    x = (sites-.5)/N
    p = (x-.5)/1.1
    tests = np.stack((p, (2*p**2-1)/4))
    phase = np.sin(2.1*x) + .27*x
    shift = .33 + .15*np.cos(x[inside])
    A0 = sine_quotient(sites-labels[:, None], shift[:, None])
    perturbation = .025*np.cos(x[inside, None] + 1.3*x)

    def data(z):
        u, v = z
        return (A0*(1+.15*np.sin(u)) + np.cos(v)*perturbation,
                1.2 + .1*np.cos(u+v))

    direct = np.zeros(3, dtype=complex)
    marked = [0, 3]  # one exterior particle, one interior vacancy
    for J in combinations(range(len(x)), N):
        mask = np.zeros(len(x), bool)
        mask[list(J)] = True
        change = mask.astype(int) - inside.astype(int)
        A, factor = data(tests@change)
        term = factor*np.linalg.det(A[:, mask])**2*np.exp(1j*phase@change)
        direct[0] += term
        direct[1:] += term*abs(change[marked])

    bandwidth = 2*N+1
    size = 2*bandwidth+1
    modes = np.arange(-bandwidth, bandwidth+1)
    z = 2*pi*np.array(np.meshgrid(modes, modes)).reshape(2, -1)/size
    frequencies = np.array(np.meshgrid(modes, modes)).reshape(2, -1).T
    # Each row of f is the site multiplier for a different shifted phase.
    f = np.exp(1j*(phase + frequencies@tests))
    recovered = np.zeros_like(direct)
    for point in z.T:
        A, factor = data(point)
        coeff = factor*np.exp(-1j*frequencies@point)/size**2
        # Always divide by the original ground-state phase, even when
        # deleting one column to restrict a determinant sum.
        coeff /= f[:, inside].prod(axis=1)

        def gram(mult):
            return np.linalg.det((A*mult[:, None, :])@A.T)

        total = gram(f)
        recovered[0] += coeff @ total
        for j, site in enumerate(marked):
            mult = f.copy()
            mult[:, site] = 0
            absent = gram(mult)
            recovered[1+j] += coeff @ (absent if inside[site] else total-absent)
    assert np.min(np.abs(direct)) > 1e-6
    assert_allclose(recovered, direct, atol=2e-12, rtol=2e-12)
    print("Two moving moments: total, particle and vacancy sums reproduced.")



if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so assertions are active")
    rng = np.random.default_rng(479053)
    cases = holes = particles = 0
    for N in range(2, 7):
        x = (np.arange(N)+.5)/N
        g = .3*rng.normal() + .4*np.cos(pi*x)
        tests = [(g, True), (g+.15j*x, True), (np.ones(N), False),
                 (rng.integers(-2, 3, size=N), True),
                 (np.r_[-1., np.zeros(N-1)], False)]
        for shift, smooth in tests:
            h, p = gram_test(N, shift, smooth, rng)
            cases, holes, particles = cases+1, holes+h, particles+p
    print(f"Gram sums: {cases} matrices, {holes} marked holes, {particles} marked particles.")
    density_tests()
    moment_test()
