"""Equal-energy coordinate check for Lemma 11.8 and the weak bin in Section 12.

The phases, moving charges and quadratic coordinate use the Lieb equations.
A smooth asymmetric test multiplier stands in for W_0 B_0. The calculation
checks the cancellation and Jacobians at fixed soft momenta. It does not
test the asymptotic error bound for the microscopic gas.
"""
from spectrum import Gas, lineshape
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad
from scipy.special import gammaln, roots_legendre


def pairing(Q, mach):
    gas = Gas(Q, 160)
    u = mach*gas.c
    st = gas.at(u)
    pt, et = gas.momentum_energy(st)
    Z = gas.values(st)[0]
    h = st-gas.t
    kp = -2*h/(np.pi*(1+h*h)**2)
    kappa = (1 + kp @ (gas.F[:, 1]-u*gas.F[:, 0]))/Z**2
    assert kappa > 0
    x, y = .023, .011

    def data(s):
        p, energy = gas.momentum_energy(s)
        a, b = lineshape(gas, s)[:2]
        amplitude = np.exp(.41*(p-pt) + (a-1)*np.log(x) + (b-1)*np.log(y)
                           -gammaln(a) - gammaln(b))
        return energy-et-u*(p-pt), amplitude

    def inverse(z):
        target = .5*kappa*z*z
        interval = (Q, st) if z < 0 else (st, st+1)
        s = brentq(lambda s: data(s)[0]-target, *interval,
                   xtol=2e-15, rtol=2e-15)
        de, a = data(s)
        assert abs(de-target) < 3e-13
        jac = kappa*z/(gas.values(s)[1]-u)
        assert jac > 0
        return s, jac*a

    # As z halves, compare the one-sided error with the paired error.
    center = data(st)[1]
    errors = []
    for z in (.018, .009, .0045):
        minus = inverse(-z)[1]
        plus = inverse(z)[1]
        errors.append([abs(plus/center-1), abs(.5*(plus+minus)/center-1)])
    errors = np.array(errors)
    ratios = errors[:-1]/errors[1:]
    np.testing.assert_allclose(ratios[:, 0], 2, rtol=.10)
    np.testing.assert_allclose(ratios[:, 1], 4, rtol=.025)

    # Integrate in rapidity using dp = Z ds and compare with the two
    # inverse branches, including the first two time derivatives.
    radius = .11
    left, right = inverse(-radius)[0], inverse(radius)[0]
    abscissa, weight = roots_legendre(32)
    def integrate(lo, hi, integrand):
        half = (hi-lo)/2
        return half*weight @ np.stack([integrand(lo+(1+w)*half) for w in abscissa])
    def test(d):
        d += -(u-gas.c)*x+(u+gas.c)*y
        return np.exp(-15j*d)*np.array([1, -1j*d, -d*d])
    def original(s):
        d, a = data(s)
        return a*gas.values(s)[0]*test(d)
    def paired(z):
        return (inverse(z)[1]+inverse(-z)[1])*test(.5*kappa*z*z)
    ref = integrate(left, right, original)
    res = integrate(0, radius, paired)
    np.testing.assert_allclose(res, ref, rtol=1e-7, atol=1e-11)
    print("Q=%g M=%g  last ratios %.5f %.5f" % (Q, mach, *ratios[-1]))


def weak_bin():
    vel = 4*np.pi*140*5.3e-9*1e3
    Q = brentq(lambda q: Gas(q, 800).c*vel-.25, 52., 53.5)
    gas = Gas(Q, 800)
    _, _, theta, ratio, xi = lineshape(gas, gas.at(1.02/vel))
    power = 1+theta
    target = (3**power-1)/(2*(1-xi)**theta)
    weak = quad(lambda s: s**theta, 1, 3)[0]
    def side(length):
        return quad(lambda s: 1., 0, length, weight="alg", wvar=(theta, 0))[0]
    numeric = weak/(side(1-xi)+ratio*side(1+xi))
    np.testing.assert_allclose(numeric, target, rtol=1e-10)
    assert round(numeric, 5) == .01265
    print("weak bin/peak %.9f, k_B times 1 nK/h %.5f Hz" %
          (numeric, 1.380649e-23*1e-9/6.62607015e-34))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    for Q, mach in ((.5, 2.5), (.5, 4.), (1., 1.9)):
        pairing(Q, mach)
    weak_bin()
