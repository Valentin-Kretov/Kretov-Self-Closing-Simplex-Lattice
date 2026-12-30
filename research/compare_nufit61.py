"""External comparison only. Normal ordering, NuFIT 6.1 IC23 without SK.
https://www.nu-fit.org/sites/default/files/v61.tbl-parameters.pdf
Project targets from rows 2 and 3. No constants imported into verify_mass_operator.
"""
from cmath import exp
from math import sqrt,cos,acos,radians,degrees,isclose
from itertools import product


def check(ok):
    if not ok:
        raise ValueError("PMNS consistency check")


def matrix(x,y,z,delta):
    s,t,u = map(sqrt,(x,y,z))
    c,d,v = map(sqrt,(1-x,1-y,1-z))
    w = exp(1j*delta)
    return [[c*d,s*d,t*w.conjugate()],
            [-s*v-c*u*t*w,c*v-s*u*t*w,u*d],
            [s*u-c*v*t*w,-c*u-s*v*t*w,v*d]]


def test(x,y,z,r,delta):
    m = matrix(x,y,z,delta)
    for i,j in product(range(3),repeat=2):
        check(abs(sum(a*b.conjugate() for a,b in zip(m[i],m[j]))-int(i==j))<1e-12)
    h = [sum(w*a*b.conjugate() for w,a,b in zip((0,r,1),m[0],row)) for row in m]
    a = r*sqrt(x*(1-x))
    b = sqrt(y)*(1-r*x)
    difference = (1-y)*((a*a-b*b)*(1-2*z)+4*a*b*sqrt(z*(1-z))*cos(delta))
    check(isclose(abs(h[1])**2-abs(h[2])**2,difference,abs_tol=1e-14))
    c = (b*b-a*a)*(1-2*z)/(4*a*b*sqrt(z*(1-z)))
    check(abs(c)<1)
    return degrees(acos(c)),abs(h[1])/abs(h[2])


def main():
    x,y,r = .3088,.02249,7.537e-5/2.521e-3
    z = 6/11
    delta = radians(188.4)
    a,ratio = test(x,y,z,r,delta)
    for branch in (a,360-a):
        check(abs(test(x,y,z,r,radians(branch))[1]-1)<1e-12)
    print(f"Equal links at target theta23: {a:.6f} or {360-a:.6f} deg")
    print(f"Target PMNS modulus ratio |H_e_mu|/|H_e_tau|: {ratio:.9f}")
    # Monotonicity of A/B on this box gives bounds at opposite corners.
    rl,rh = 7.236e-5/2.592e-3,7.823e-5/2.454e-3
    angles = [test(xi,yi,z,ri,delta)[0] for xi,yi,ri in
              product((.2893,.3295),(.02070,.02420),(rl,rh))]
    low,high = min(angles),max(angles)
    check(high<185.4 and 360-high>191.4)
    print(f"Input box: [{low:.5f},{high:.5f}] or [{360-high:.5f},{360-low:.5f}] deg")
    geom = (3-sqrt(5))/(3+sqrt(5))
    check(geom**2<rl<rh<geom)
    print(f"Mass-squared ratio input box [{rl:.8f},{rh:.8f}]")


if __name__ == "__main__":
    main()
