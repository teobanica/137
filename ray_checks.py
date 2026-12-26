"""Numerical Fourier checks for the particle ray. Run python3 ray_checks.py.

Use J(t)=D exp(i phi) t^(-1-theta) for t>=1, zero for 0<t<1,
and conjugate values at -t. This is a local model for the singularity,
not a microscopic spectrum. The weak-tail tests add a smaller correction.
"""
from checks import coefficients
import mpmath as mp
from scipy.optimize import brentq

pi = mp.pi


def close(x, y, tol=1e-10):
    assert abs(x-y) < tol*max(1, abs(y)), (x, y, tol)


def test(theta, b):
    a = theta + mp.mpf('.5') - b
    assert 0 < b < a and mp.sqrt(a)+mp.sqrt(b) < 1
    # H_* = 1. Independent reference from subtracted real-space quadrature.
    left, right = map(mp.mpf, coefficients(float(a), float(b), float(theta)))
    D = pi*mp.sqrt(pi)/mp.gamma(mp.mpf('.5')-theta)
    phase = pi*(a-b-mp.mpf('.5'))/2
    amp = D*mp.exp(1j*phase)/pi

    def inverse(x, primitive=False, weak=False):
        # E_n(-ix) = integral from 1 to infinity of exp(ixt) t^(-n).
        # A bin average uses differences of its primitive E_{n+1}(-ix)/i.
        z = -1j*x
        n = 1+theta+int(primitive)
        factor = -1j if primitive else 1
        if theta:
            val = mp.re(factor*amp*mp.expint(n, z))
        else:
            # Use E_2(z)-1 to cancel the common primitive constant.
            e1 = -mp.ci(abs(x))+1j*mp.sign(x)*(pi/2-mp.si(abs(x)))
            val = mp.re(factor*amp*(mp.expm1(-z)-z*e1 if primitive else e1))
        if weak and theta:
            # For theta=-.24 this extra tail is not absolutely integrable.
            val += mp.re(factor*(1+1j)*mp.expint(n+mp.mpf('.15'), z))/4
        if weak and not theta:
            # Add log(log(e/|x|)) on |x|<1. Its Fourier tail is of order
            # 1/(t log t) by integration by parts. No finite parts exist.
            k = 1-mp.log(abs(x))
            val += (x*mp.log(k)+mp.sign(x)*mp.e*mp.e1(k)
                    if primitive else mp.log(k))/20
        return val

    h = mp.mpf('1e-26')
    if theta:
        base = amp.real/theta
        for sign, ref in [(-1, left), (1, right)]:
            close((inverse(sign*h)-base)/h**theta, ref)
        shift = mp.tanh(-mp.log(right/left)/(2*theta))
    else:
        close((inverse(-h)-inverse(-2*h))/mp.log(2), left)
        close(inverse(h)-inverse(-h), right)
        base = -amp.real*mp.euler + pi*amp.imag/2  # F_-
        close(inverse(-h)+left*mp.log(h), base)
        shift = mp.tanh(right/(2*left))

    # After adding the quadratic turning energy, the comparison density
    # is K1 int_{max(0,z)}^R (t-z)^(a-1) t^(b-1/2) dt. Use incomplete
    # beta integrals at a finite cutoff to cross-check the time route.
    K1 = D/(mp.gamma(a)*mp.gamma(b+mp.mpf('.5')))
    R = mp.mpf('.01')
    def form(z):
        if z < 0:
            val = mp.betainc(b+mp.mpf('.5'), -theta, 0, R/(R-z))
        else:
            val = mp.betainc(a, -theta, 0, 1-z/R)
        return K1 * abs(z)**theta * val
    if theta:
        for sign, ref in [(-1, left), (1, right)]:
            close((form(sign*h)-K1*R**theta/theta)/h**theta, ref)
    else:
        close((form(-h)-form(-2*h))/mp.log(2), left)
        close(form(h)-form(-h), right)
    if theta < 0:
        assert form(-3*h) > form(-6*h) > 0


    def peak(w, weak):
        def derivative(d):
            d = mp.mpf(d)
            return float(inverse(w*(d+1), False, weak)
                         -inverse(w*(d-1), False, weak))
        def height(d):
            d = mp.mpf(d)
            return (inverse(w*(d+1), True, weak)
                    - inverse(w*(d-1), True, weak))/(2*w)
        d = brentq(derivative, -.999999, .999999, xtol=1e-13)
        H = height(d)
        assert H > max(height(d-.01), height(d+.01))
        if not weak:
            close(d, shift)
            if theta:
                close((H-base)/w**theta, left*(1-shift)**theta/(1+theta))
            else:
                close(H, base+left*(1-mp.log(w*(1-shift))))
        return d, H

    for weak in [False, True]:
        # At the logarithm the weak perturbation decays only logarithmically.
        width = mp.exp(-200) if weak and not theta else h
        (d, H), (d2, H2), (_, H4) = [peak(j*width,weak) for j in (1, 2, 4)]
        tol = 5e-4 if weak else 1e-10
        close(2*d2-d, shift, tol)
        close((H4-H2)/(H2-H), 2**theta, tol)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so assertions are active")
    with mp.workdps(52):
        for th, b in [('.21','.008'), ('0','.09'), ('-.24','.05')]:
            test(mp.mpf(th), mp.mpf(b))
    print("Particle ray: 3 time and form-factor profiles, 18 bin maxima, 6 inverse tests passed.")
