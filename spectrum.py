"""Floating point illustrations. All physical velocities in mm/s unless stated.
Output data are numerical illustrations, not used for the interval proofs.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
from scipy.special import roots_legendre
from scipy.optimize import brentq
from scipy.linalg import solve
from math import sqrt, pi, sin, cos, tanh, log
from functools import lru_cache
import mpmath as mp
from argparse import ArgumentParser

@lru_cache(None)
def rule(m):
    return roots_legendre(m)

class Gas:
    def __init__(self,Q,m=None):
        self.Q=Q
        if m is None: m=max(80,int(18*Q+40))
        x,w=rule(m)
        self.t=x*Q
        h=np.sqrt(w*Q)
        t=self.t
        G=h[:,None]*h/(pi*(1+(t[:,None]-t)**2))
        rhs=np.column_stack([np.ones(m),t,(np.arctan(t-Q)+np.arctan(t+Q))/pi])
        self.F=solve(np.eye(m)-G,h[:,None]*rhs,assume_a='pos')*h[:,None]
        self.n=sum(self.F[:,0])/(2*pi)
        self.gamma=1/self.n
        self.d,self.c,_=self.values(Q)
        self.K=self.d**2
    def values(self,s):
        Q=self.Q
        z,w,h=np.array([1,s,(np.arctan(s-Q)+np.arctan(s+Q))/pi])+1/(pi*(1+(s-self.t)**2))@self.F
        return z,w/z,1-h
    def charges(self,s):
        z,u,y=self.values(s)
        return z/self.d,y*self.d
    def mu(self,s):
        A,B=self.charges(s)
        return 1-(A*A+B*B)/2
    def critical(self):
        Q=self.Q
        sc=brentq(lambda s:self.mu(s)-.5,Q,Q+10+2/sqrt(Q))
        return sc,self.values(sc)[1]/self.c
    def at(self,u):
        return brentq(lambda s:self.values(s)[1]-u,0,2*u+2*self.Q+1)
    def momentum_energy(self,s):
        Q=self.Q
        I=(np.arctan(s-self.t)-np.arctan(Q-self.t))/pi
        return (np.array([s-Q, .5*(s-Q)*(s+Q)])+I@self.F[:,:2])

def lineshape(g,s):
    A,B=g.charges(s)
    a=((A+B)/2)**2
    b=((A-B)/2)**2
    r=a+b-.5
    R=cos(pi*b)/sin(pi*a)
    shift=tanh(-log(R)/(2*r)) if abs(r)>1.e-10 else tanh(.5*pi*np.tan(pi*b))
    return a,b,r,R,shift

def edge():
    mp.mp.dps=55
    m=230
    v=[(2*mp.pi)**j*mp.bernoulli(j+1)/(j+1) for j in range(m+1)]
    a=[mp.mpf(1)]
    for i in range(1,m+1):
        a.append(-mp.fsum(v[k]*a[i-k] for k in range(1,i+1))/i)
    def prim(z,n):
        return mp.fsum(x*z**(i+n)/mp.factorial(i+n) for i,x in enumerate(a) if i+n>=0)
    w=mp.findroot(lambda x:prim(x,0)-1/mp.sqrt(2),(.66,.67))
    Hp,H,T,I=[prim(w,j) for j in [-1,0,1,2]]
    psi=T/H
    eta=-T/(8*Hp)
    v0=3*psi/4
    v1=(3*eta/4)*(1-psi*Hp/H)+psi/(8*mp.pi)+15*I/(32*H)-9*psi**2/32
    m1=v0/(4*mp.pi)+v1/2
    print("w0 Hprime T I Psi eta b0 V1 b1 D0")
    print(" ".join(mp.nstr(x,17) for x in [w,Hp,T,I,psi,eta,v0,v1,m1,3*psi**2/8]))

def nominal(m):
    h=6.62607015e-34
    mRb=1.44316e-25
    v0=4*pi*140*5.3e-9*1e3
    scale=mRb*(v0/1e3)**2/h
    Q=brentq(lambda q: Gas(q,m).c*v0-.25,52.,53.5)
    g=Gas(Q,m)
    s=g.at(1.02/v0)
    p,e=g.momentum_energy(s)
    sc,mc=g.critical()
    print("N Q gamma K M* u* s B/h k mu R offset")
    print(m," ".join("%.11g"%v for v in [Q,g.gamma,g.K,mc,mc*.25,s,scale*(1.02/v0*p-e),p*mRb*(v0/1e3)*2*pi/h*1e-6,g.mu(s),*lineshape(g,s)[-2:]]))
    return g

def grid():
    print("Q gamma c w* M* J* B2crit theta(s=0)")
    for Q in [.005,.02,.1,.25,.5,1,2,5,10,20,50,100]:
        g=Gas(Q)
        s,M=g.critical()
        print(" ".join("%.10g"%v for v in [Q,g.gamma,g.c,s-Q,M,g.n*M*g.c,g.charges(s)[1]**2,.5-g.mu(0)]))
    q=brentq(lambda Q:Gas(Q).mu(0)+.5,.1,3)
    print("hole transition Q gamma",q,Gas(q).gamma)

def extra(g):
    print("Q M_s M_*")
    for gas in [Gas(1.),g]:
        q=gas.Q
        ss=brentq(lambda s:np.prod(gas.charges(s))-.5,q,q+10.)
        print(q,gas.values(ss)[1]/gas.c,gas.critical()[1])
    a,b,r,R,shift=lineshape(g,g.at(4.08*g.c))
    print("Fixed-p coefficient ratio and peak height factor",sin(pi*b)/sin(pi*a),2**(-r))
    print("M mu a b theta ratio shift")
    for M in [1.005,1.01,1.02,g.critical()[1],1.03,1.05,1.1,1.5,2,4.08]:
        s=g.at(g.c*M)
        print(" ".join("%.10g"%v for v in [M,g.mu(s),*lineshape(g,s)]))
    print("Strong coupling residual coefficient, target",15/2+pi**2/6)
    for Q in [.01,.001,.0001,.00001]:
        t=Gas(Q)
        print(Q,(pi*pi*t.critical()[1]/t.gamma**1.5-1)*t.gamma)

def rubidium_plot(g):
    """Two model dispersions in the step frame. Use wave numbers in um^-1."""
    h, mass = 6.62607015e-34, 1.44316e-25
    hbar = h/(2*pi)
    vg = 4*pi*140*5.3e-9
    u, c = 1.02e-3, .25e-3
    scale = mass*vg/hbar*1e-6
    factor = mass*vg**2/h
    def bog(k):
        q = k*1e6
        return q*(u-np.hypot(c,hbar*q/(2*mass)))/(2*pi)
    def ll(k):
        s = brentq(lambda r: g.momentum_energy(r)[0]*scale-k,
                   g.Q,g.Q + k/scale + 1.)
        p,e = g.momentum_energy(s)
        return factor*(e-u/vg*p)
    # Solve u = (c^2+2x^2)/sqrt(c^2+x^2), x=hbar k/(2m).
    t = (u+sqrt(u*u+8*c*c))/4
    kb = 2*mass/hbar*1e-6*sqrt(t*t-c*c)
    kt = g.momentum_energy(g.at(u/vg))[0]*scale
    assert abs(bog(kb)-100.423213)<1.e-6
    assert abs(ll(kt)+100.206416)<1.e-6
    for name,f,turn,level in [('bog',bog,kb,80.),('lieb',ll,kt,-80.)]:
        cuts = [brentq(lambda k:f(k)-level,lo,hi) for lo,hi in
                [(0.,turn),(turn,2.60)]]
        xs = sorted([*np.linspace(0,2.60,181),turn,*cuts])
        assert all(abs(f(x)-level)<1.e-8 for x in cuts)
        assert abs(f(turn+.00001)-f(turn-.00001))<1.e-7
        np.savetxt(name+'.dat', [(x,f(x)) for x in xs])
        print(name, "turn k and Hz", "%.8f %.8f"%(turn,f(turn)),
              "k at |80 Hz|", "%.8f %.8f"%tuple(cuts))


def plot_data():
    rows=[]
    for q in np.geomspace(.008,64,100):
        g=Gas(q)
        s,M=g.critical()
        rows.append((g.gamma,M-1,g.n*g.c*M,s-q))
    np.savetxt("curve.dat",rows)
    for q in [.1,1.,10.]:
        g=Gas(q)
        rows=[(x,g.mu(g.at(g.c*(1+x)))) for x in np.geomspace(.005,200.,110)]
        np.savetxt("mu%g.dat"%q,rows)
    g=Gas(1.)
    for sign in ['left','right']:
        ss=np.linspace(.00001,1.,90) if sign=='left' else np.geomspace(1.,35.,110)
        np.savetxt(sign+".dat",[(g.values(s)[1]/g.c,1.5-g.mu(s)) for s in ss])
    for q in [.2,1.,5.]:
        g=Gas(q)
        ss=q+np.geomspace(.00001,5000.,130)
        np.savetxt("AB%g.dat"%q,[g.charges(s) for s in ss])
    for M in [1.2,2.,4.]:
        g=Gas(1.)
        s=g.at(g.c*M)
        a,b,r,R,delta=lineshape(g,s)
        rows=[]
        for t in np.linspace(-2,2,201):
            def prim(y):
                return (-(-y)**(1+r) if y<0 else R*y**(1+r))/(1+r)
            z=(prim(t+1)-prim(t-1))/2
            y=(prim(delta+1)-prim(delta-1))/2
            rows.append((t,np.sign(r)*(y-z)))
        np.savetxt("bin%g.dat"%M,rows)
        print("bin M r R displacement",M,r,R,delta)

if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--plots",action="store_true",help="also write the data for the plots in the current directory")
    args=parser.parse_args()
    edge()
    grid()
    for m in (500,800,1200):
        g=nominal(m)
    extra(g)
    if args.plots:
        plot_data()
        rubidium_plot(g)

