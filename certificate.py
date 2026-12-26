"""Exact rational checks for Spectral weights in a flowing rubidium gas.
Python 3.10+ standard library only. Runtime is typically a few seconds.
"""
from fractions import Fraction as F
from math import comb, factorial
from functools import lru_cache

def small(x):
    # 19 terms, alternating for |x| <= 1/2
    assert abs(x)<=F(1,2)
    s=F(0)
    for i in range(18,-1,-1):
        s=F(1,2*i+1)-x*x*s
    y=x*s
    return min(y,y-x**39/39), max(y,y-x**39/39)

p0=16*small(F(1,5))[0]-4*small(F(1,239))[1]
p1=16*small(F(1,5))[1]-4*small(F(1,239))[0]
P=F('3.141592653589')
T=F('3.141592653590')
assert P<p0<p1<T

@lru_cache(None)
def atan(x):
    x=F(x)
    assert x>=0
    if x>1:
        a,b=atan(1/x)
        return P/2-b,T/2-a
    if x>F(1,2):
        a,b=small((x-1)/(x+1))
        return P/4+a,T/4+b
    return small(x)

def ar(x):
    return atan(x)[0]
def au(x):
    return atan(x)[1]
def ker(x):
    return 1/(P*(1+x*x))
def mprime(x):
    return 2*x/(T*(1+x*x)**2)

def edge_check():
    # c_j = H^{(j)}(0)/(2 pi)^j is rational.
    m=70
    bern=[F(1)]
    for i in range(1,m+2):
        bern.append(-sum(comb(i+1,j)*bern[j] for j in range(i))/(i+1))
    c=[F(1)]
    for i in range(1,m+1):
        c.append(-sum(bern[k+1]*c[i-k]/(k+1) for k in range(1,i+1))/i)
    for v in [F(66,100),F(67,100)]:
        lo=hi=F(0)
        for j in range(m+1):
            t=c[j]*(2*v)**j/factorial(j)
            lo+=min(t*P**j,t*T**j)
            hi+=max(t*P**j,t*T**j)
        tail=v**(m+1)*((m+2)-(m+1)*v)/(1-v)**2
        if v==F(66,100):
            assert lo-tail>0 and 2*(lo-tail)**2>1
        else:
            assert 0<lo-tail and 2*(hi+tail)**2<1
        print("edge",float(v),float(lo-tail),float(hi+tail))
    assert 2*F('.66')*ar(F(100,66))>1
    assert (ar(4)+ar(F('.66'))-au(F('4.66')))/T>F('.17')

def ends():
    e=list(map(F,['.3','.6','1','1.25','1.5']))
    for l,h in zip(e,e[1:]):
        r=ker(l)+au(h)/(P*(P-2*au(h/2)))
        assert r*r<min(mprime(l),mprime(h))
        print("upper r^2 and lower bound on -kernel derivative",float(r*r),float(min(mprime(l),mprime(h))))

def bound(l,h,t,u):
    # Box L in [l,h], w in [t,u].
    rmax=ker(l)+au(h)/(P*(P-2*au(h/2)))
    R=max(2*l,1/rmax)
    m=max(F(3),R/h-1)
    z=max(l+t+1/(l+t),h+u+1/(h+u))
    D=max(F(0),(ar(l)+ar(t)-au(l+t))/T)
    B2=max(D*(2-D),(2*(1+ar(l)/T)*ar(1/(u+h/2))/T)**2)
    return B2*(2+(R+m*t)/z)

def cover(l,h,t,u,depth=0):
    v=bound(l,h,t,u)
    if v>F('1.01'):
        return 1,depth,v
    assert depth<32
    if (h-l)*(t+u)>=(u-t)*(l+h):
        q=(l+h)/2
        sub= [(l,q,t,u),(q,h,t,u)]
    else:
        q=(t+u)/2
        sub= [(l,h,t,q),(l,h,q,u)]
    a,b=[cover(*box,depth+1) for box in sub]
    return a[0]+b[0],max(a[1],b[1]),min(a[2],b[2])

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so assertions are active")
    edge_check()
    ends()
    v=list(map(F,['.01','.1','.3','.6','1','1.5','2','4']))
    total=0
    for l,h in zip(v,v[1:]):
        n,m,b=cover(l,h,F('.66'),F(4))
        print("interval, leaves, maximum depth, lower bound",float(l),float(h),n,m,float(b))
        total+=n
    assert total==134
    print("All checks passed in",total,"boxes.")

