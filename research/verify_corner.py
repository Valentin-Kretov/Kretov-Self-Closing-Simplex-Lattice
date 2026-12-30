"""Exact compact modes and linear response, with a scalar period quadrature."""
from fractions import Fraction as F
from math import fsum, sin, sqrt, pi
from verify_kscsl import X,N,C,lap
from verify_koide_flow import require,delta

U = [x*y*z for x,y,z in X]
D = [x*x-y*y for x,y,z in X]


def quadrature(a,n=256):
    s = [sin((i+0.5)*pi/(2*n))**2 for i in range(n)]
    p = [4-2*a*a*(1+t)+a**4*(1+t+t*t) for t in s]
    t = 2*pi*fsum(1/sqrt(x) for x in p)/n
    dt = 4*pi*a*fsum((1+y-a*a*(1+y+y*y))/x**1.5 for x,y in zip(p,s))/n
    return t,dt


def maximum(n=256):
    lo,hi = 0.85,0.95
    require(quadrature(lo,n)[1]>0>quadrature(hi,n)[1],"period bracket")
    for _ in range(48):
        mid = (lo+hi)/2
        if quadrature(mid,n)[1]>0:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def restoring(x):
    return 4*x-4*x**3+3*x**5


def probe(i):
    # Taylor derivatives of the tangent field at the turning point A=1.
    # Up to first contact and return, only the zeroth order Hessian can
    # occur in the first affected derivative. Test the frozen moment.
    left = right = delta(i)
    for k in range(1,8):
        def step(v,shift):
            return [a+(1+shift*u*u)*b for a,b,u in zip(lap(v),v,U)]
        left,right = step(left,3),step(right,0)
        if left[i]!=right[i]:
            return k,left[i]-right[i]
    raise ValueError("unseen corner")


def main():
    require(lap(U)==[3*x for x in U] and lap(D)==[3*x for x in D],"modes")
    require(not any(x*y for x,y in zip(U,D)), "disjoint supports")
    for a,b in [(F(2,3),F(-1,4)),(F(1),F(1)),(F(0),F(-2))]:
        field = [a*x+b*y for x,y in zip(U,D)]
        grad = [l+v*(v*v-1)*(3*v*v-1) for l,v in zip(lap(field),field)]
        require(grad == [restoring(a)*x+restoring(b)*y for x,y in zip(U,D)],
                "two nonlinear oscillators")
    h = [[2-3*x[i]**2 for x in X] for i in range(3)]
    for f in h:
        for g in h:
            require(sum(r*r*x*y for r,x,y in zip(U,f,g))==8,"corner Gram")
    require(probe(C)==(7,864), "central return")
    require(all(probe(i)==(5,48) for i in N[C]), "port return")
    # xyz is invisible at ports. All three port pairs see zero on this mode.
    require(U[C]==0 and all(U[i]==0 for i in N[C]), "port support")
    a = maximum()
    t,der = quadrature(a)
    require(abs(a-maximum(128))<1e-12 and abs(der)<1e-12,"quadrature")
    require(t>max(quadrature(a+j)[0] for j in (-0.001,0.001)), "local peak")
    print(f"Corner PASS | t^10 ports, t^14 center | A*={a:.12f}, T*={t:.12f}")


if __name__ == "__main__":
    main()
