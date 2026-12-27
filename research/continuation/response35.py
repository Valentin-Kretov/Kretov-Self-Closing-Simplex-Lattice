"""K-SCSL 31–35. Slow phase in the rotating sector of §9, c0=a=mu=1."""
import csv
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gauge_and_metric import bloch, coupling, axes

def check(a,b,tol=2e-10):
    np.testing.assert_allclose(a,b,rtol=tol,atol=tol)

def coeff(s,t,omega=3):
    sig2=(s-1)*(3*s-1)
    d=omega-sig2
    if not (s>=1 and d>t>=0):
        raise ValueError("outside branch")
    K=(d-t)/(d-t/3)
    Z=(6*s*s-6*s+1)/(s*(3*s-2))
    K0=(omega-t)/(omega-t/3)
    rho=s*(s-1)*(2*s-1)
    return rho,K,Z,K/Z,s*s*(K/K0)**3/Z,s*s*(K/K0)*Z

def exact():
    for t in (Q(0),Q(1,25)):
        h=4*t/(3*(3-t)*(3-t/3))
        print("b² =",t,"h =",h,"dlnN =",-3*h/4,"dlnB =",1-h/4)
        for i in range(101):
            s=Q(200+i,200)
            rho,K,Z,v,N4,B4=coeff(s,t)
            K0=coeff(Q(1),t)[1]
            assert N4/B4==(v/K0)**2 and N4*B4==(s*K/K0)**4
            assert rho==s*((s-1)*(3*s-1)+(s-1)**2)/2
            assert v==K*(3*s*s-2*s)/(6*s*s-6*s+1)
            if t==0:
                assert (N4-1)*(6*s*s-6*s+1)==(s-1)**2*(3*s*s+4*s-1)
        print("s=5/4:",coeff(Q(5,4),t))
    assert coeff(Q(5,4),Q(0))[3]==Q(35,46)
    assert Q(6,26)*Q(13,12)*4==1
    assert Q(119,135)**2-(1-Q(6,26))==Q(1843,236925)

def eigen_speed(s,t,k):
    # Full 124-dimensional first-order generator, without the reduced speed.
    w2=(s-1)*(3*s-1)
    G=coupling(0,np.sqrt(t))
    P=np.block([[bloch(k),G],[G.T,(3-w2)*np.eye(4)]])
    R=P+np.diag([4*s*(3*s-2)]*27+[0]*4)
    z=np.zeros_like(R)
    H=np.block([[R,z],[z,P]])
    J=np.kron([[0,-1],[1,0]],np.eye(31))
    L=np.block([[0*H,np.eye(62)],[-H,-2*np.sqrt(w2)*J]])
    y=np.linalg.eigvals(L)
    check(y.real,0,1e-8)
    return min(abs(y))**2/(k@k)

def run():
    exact()
    errors=[]
    with Path(__file__).with_name('response35.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['b2','s','rho','K','Z','speed_sq','relative_N','relative_B'])
        for t in (0.,.04):
            for i in range(51):
                s=1+i/100
                rho,K,Z,v,N4,B4=coeff(s,t)
                out.writerow([t,s,rho,K,Z,v,N4**.25,B4**.25])
            h=4*t/(3*(3-t)*(3-t/3))
            def metric(ds):
                return np.log(coeff(1+ds,t)[4:])/4
            eps=1e-5
            check((4*metric(eps)-metric(2*eps))/(2*eps),[-.75*h,1-.25*h],3e-9)
            for s in (1.,1.05,1.25,1.5):
                v=coeff(s,t)[3]
                for axis in axes:
                    x=eigen_speed(s,t,.02*axis)
                    y=eigen_speed(s,t,.01*axis)
                    errors.append(abs((4*y-x)/3-v))
    print("24 Bloch extrapolations max abs error",max(errors))
    if max(errors)>1e-7:
        raise ArithmeticError("dispersion")
    # Energy variation of compact-angle U(1) with frozen, positive lapse speed weights.
    rng=np.random.default_rng(35)
    for _ in range(100):
        v,Z0,E,F=rng.uniform(.25,2,4)
        e,b=v*Z0,v/Z0
        check(e*b,v*v)
        H=lambda w:.5*w*Z0*E**2+w/Z0*(1-np.cos(F))
        check((H(v+1e-5)-H(v-1e-5))/2e-5,H(v)/v)
    print("PASS")
if __name__=='__main__':
    run()
