"""Numerical cross-checks for Sections 7-8. Run with python3 checks.py.

The probe and curvature prefactor is one. Integrals use the frozen edge
model, independent of the closed formulas for the line shape.
"""
import spectrum
import numpy as np
from scipy.integrate import quad
from scipy.optimize import least_squares, minimize_scalar
from numpy.testing import assert_allclose

pi = np.pi


def integral(f, left, right=0.):
    """Integral on (0,1) with weight x**left * (1-x)**right."""
    return quad(f, 0., 1., weight="alg", wvar=(left, right),
                epsabs=2e-12, epsrel=2e-12)[0]


def exterior(a, b):
    """Integrate y**(-a) (1+y)**(-b) on the half-line, subtracting
    y**(-a-b) everywhere in the finite-cusp case. Split at y=1 and
    invert the second interval, using expm1 to avoid cancellation.
    """
    f = lambda x: (1+x)**(-b)
    low = integral(f, -a)
    if a+b > 1:
        return low + integral(f, a+b-2)
    tail = lambda x: np.expm1(-b*np.log1p(x))/x if x else -b
    return low - 1/(1-a-b) + integral(tail, a+b-1)


def coefficients(a, b, theta):
    """Return left/right power coefficients or log coefficient and jump."""
    lo, hi = np.sin(pi*a), np.sin(pi*b)
    mu = .5-theta
    inside = hi*integral(lambda x: 1., -.5, -mu)
    if theta:
        return lo*exterior(.5, mu), inside + lo*exterior(mu, .5)
    # Symmetric cut at |x|=1. The change y=sqrt(x*x-t) removes
    # the singularity at the positive-energy root.
    def outside(t, end):
        return 2*lo*quad(lambda y: 1/np.sqrt(y*y+t), 0., end,
                         epsrel=1e-12)[0]
    t = 1e-12
    log_coeff = (outside(t, 1.)-outside(4*t, 1.))/np.log(4.)
    jump = inside+outside(t, np.sqrt(1-t))-outside(t, 1.)
    return log_coeff, jump


def recover(theta, left, right):
    cot = ((np.cos(pi*theta)-right/left)/np.sin(pi*theta)
           if theta else right/(pi*left))
    a = np.arctan2(1., cot)/pi
    b = .5+theta-a
    assert 0 < b < a and np.sqrt(a)+np.sqrt(b) < 1
    target = np.array([np.sqrt(a)+np.sqrt(b), np.sqrt(a)-np.sqrt(b)])

    def residual(log_state):
        q, w = np.exp(log_state)
        return spectrum.Gas(q, 112).charges(q+w)-target

    fit = least_squares(residual, [0., 0.], bounds=(-7., 4.),
                        gtol=1e-14, xtol=1e-14, ftol=1e-14)
    assert fit.success and np.linalg.norm(fit.fun) < 1e-9
    return np.exp(fit.x)


def check_bin(theta, left, right, shift, h):
    # Average the unbinned singular profile over a bin of half-width h.
    # Split at zero and substitute |energy|=y**2 in each half.
    def average(d):
        def piece(side, end):
            def density(y):
                if theta:
                    return 2*y*(right if side else left)*y**(2*theta)
                return 2*y*(-2*left*np.log(y)+side*right)
            return quad(density, 0., np.sqrt(end), epsabs=1e-13,
                        epsrel=1e-12)[0]
        return (piece(0, h*(1-d))+piece(1, h*(1+d)))/(2*h)

    peak = minimize_scalar(lambda d: -average(d), bounds=(-1., 1.),
                           method="bounded", options={"xatol": 1e-10})
    assert peak.success
    height = (left*(h*(1-shift))**theta/(1+theta) if theta
              else left*(1-np.log(h*(1-shift))))
    assert_allclose(peak.x, shift, atol=2e-6, rtol=0.)
    assert_allclose(-peak.fun, height, rtol=1e-9, atol=1e-10)


def main():
    count = 0
    for q in (.12, 1., 4.):
        gas = spectrum.Gas(q, 160)
        wc = gas.critical()[0]-q
        for scale in (.25, .75, 1., 2.3):
            w = scale*wc
            a, b, theta, ratio, shift = spectrum.lineshape(gas, q+w)
            if scale == 1:
                assert abs(theta) < 1e-10
                theta = 0.
            left, right = coefficients(a, b, theta)
            if theta:
                assert theta*left < 0 and theta*right < 0
                assert_allclose(right/left, ratio, rtol=1e-10)
            else:
                assert_allclose(ratio, 1., rtol=1e-10)
                assert_allclose(right/(pi*left), np.tan(pi*b), atol=1e-10)
            assert_allclose(recover(theta, left, right), [q, w], rtol=2e-7)
            for h in (.2, .007):
                check_bin(theta, left, right, shift, h)
            count += 1
    print(f"Passed {count} line shapes and state recoveries, {2*count} bin checks.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so assertions are active")
    main()
