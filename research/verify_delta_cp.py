"""One Delta(27) link, the neutral covariance and the oscillation invariant."""
from cmath import exp
from fractions import Fraction as F
from itertools import product
from math import comb, pi, sqrt
from verify_mass_operator import catalogue, mul, near, require

IX = range(3)
OMEGA = complex(-0.5,sqrt(3)/2)
ROOT = (1,OMEGA,OMEGA.conjugate())


def link(a,b,c):
    return [[ROOT[(c+a*b-b*j)%3] if i==(j+a)%3 else 0
             for j in IX] for i in IX]


def hamiltonian(sign,w,t):
    g = [[0,0,0],[0,1,sign],[0,sign,5]]
    return [[g[i][j]+t*(2*(i==j)-w[i][j]-w[j][i].conjugate())
             for j in IX] for i in IX]


def loop(h):
    return h[0][1]*h[1][2]*h[2][0]


def coefficients(sign,t):
    # Characteristic polynomial of H-2t I in the CP-active cases.
    b = 5-3*t*t-sign*t
    c = (6+sign)*t*t+2*t**3
    disc = 36*b*b-4*b**3+864*c-27*c*c-108*b*c
    return b,c,disc


def certify(sign):
    # Bernstein-type certificate on 0 <= t <= 2 via t=2x/(1+x).
    # D is degree <=6. Seven exact samples certify all coefficients.
    d = [400,-60*sign,1740+324*sign,756+508*sign,765+216*sign,0,0]
    for t in range(7):
        require(sum(y*t**i for i,y in enumerate(d))==coefficients(sign,t)[2],"disc")
    q = [21,3*sign,9]
    p = [49*y for y in d]
    for i,j,k in product(IX,repeat=3):
        p[i+j+k] -= q[i]*q[j]*q[k]
    cert = [sum(p[i]*2**i*comb(6-i,k-i) for i in range(k+1)) for k in range(7)]
    require(min(cert)>0,"positive on compact interval")
    # f(2) at t=2+x has only positive coefficients.
    for x in range(4):
        b,c,_ = coefficients(sign,2+x)
        require(2*b+c-16 == 10+(24+2*sign)*x+(12+sign)*x*x+2*x**3,"tail")
    p0 = F(7,64)
    require(p0**2/(1-p0)**3 < F(1,49),"r=1/8 control")
    print("sigma",sign,"certificate",cert)


def unit_spectrum(h,sign):
    b,c,disc = coefficients(sign,1)
    def f(x):
        return x**3-6*x*x+b*x+c
    roots = []
    for lo,hi in ((-2,0),(0,3),(3,7)):
        require(f(lo)*f(hi)<0,"bracket")
        for _ in range(55):
            mid = (lo+hi)/2
            if f(mid)==0:
                lo=hi=mid
                break
            if f(lo)*f(mid)<0:
                hi = mid
            else:
                lo = mid
        roots.append((lo+hi)/2+2)
    # Independent J from spectral projectors P1[e,mu] P2[mu,e].
    def shift(x):
        return [[h[i][j]-x*(i==j) for j in IX] for i in IX]
    def proj(i):
        x,y,z = roots[i],roots[i-1],roots[i-2]
        return [[w/((x-y)*(x-z)) for w in row] for row in mul(shift(y),shift(z))]
    p,q = proj(0),proj(1)
    j = (p[0][1]*q[1][0]).imag
    near(j,loop(h).imag/sqrt(disc))
    r = (roots[1]-roots[0])/(roots[2]-roots[0])
    return j,r


def main():
    # Opposite phases cancel in a symmetric ensemble, not in each state.
    total = active = 0
    js = []
    for s in (-1,1):
        certify(s)
        for a,b,c in product(IX,repeat=3):
            w = link(a,b,c)
            h = hamiltonian(s,w,1)
            total += 1
            near(abs(h[0][1]),abs(h[0][2]))
            near(loop(h).imag,s*(ROOT[a*c%3].imag if a else 0))
            phases = [exp(1j*x) for x in (0.32,-1.7,0.87)]
            changed = [[phases[i]*h[i][j]*phases[j].conjugate() for j in IX] for i in IX]
            near(abs(loop(h)-loop(changed)),0)
            conjugate = hamiltonian(s,link(a,-b,-c),1)
            near(abs(loop(conjugate)-loop(h).conjugate()),0)
            if a and c:
                active += 1
                j,r = unit_spectrum(h,s)
                js.append(j)
                if (a,b,c)==(1,0,1):
                    print(f"sigma={s} J={j:+.10f} r={r:.10f}")
    near(sum(js),0)
    require((total,active)==(54,24),"link census")
    # Check all input signs with one fixed oriented link.
    signs = [int((z[1]*z[2].conjugate()).real) for _,z in catalogue()]
    require(signs.count(-1)==signs.count(1)==48,"neutral catalogue")
    print("Delta27 PASS | 54 cases, 24 active, 30 zero | r > 1/8 for active links")


if __name__=="__main__":
    main()
