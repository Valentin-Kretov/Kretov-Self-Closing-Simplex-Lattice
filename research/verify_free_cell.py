"""Free phi^6 cell and existing central oscillator. No fitted phase or masses."""
from cmath import phase
from fractions import Fraction as F
from math import pi, sqrt
from verify_kscsl import X, N, C, R
from verify_koide_flow import project, delta, dot, require

# Equitable partition: distinguished axis, two transverse axes.
label = [3*abs(x)+abs(y)+abs(z) for x,y,z in X]
rep = [label.index(i) for i in range(6)]
mass = [label.count(i) for i in range(6)]
rows = [[label[j] for j in N[i]] for i in rep]
bright = [float(x) for x in project(delta(C))]
dark = [(y*y+z*z-2*x*x)*sqrt(2)/18 for x,y,z in X]
weight = dot(bright,bright)


def spectral():
    # H is the Hessian at zero on the full cell plus auxiliary coordinate.
    s = project(delta(C))+[F(0)]
    aux = [F(0)]*27+[F(1)]
    for g in (F(1,10), F(1,5), F(-1,5), F(1,2)):
        def shift(v):
            out = [sum(v[i]-v[j] for j in row)-3*v[i] for i,row in enumerate(N)]
            out[C] += g*v[-1]
            return out+[g*v[C]]
        x, y = shift(s), shift(aux)
        ratio = (dot(x,x)/dot(s,s))/dot(y,y)
        require(ratio == F(2,9), "variance ratio")
        for a,b in ((0,1),(0,2)):
            v = [u[a]**2-u[b]**2 for u in X]+[0]
            require(not any(shift(v)), "protected doublet")
    # Characteristic polynomial of the radial Hessian plus oscillator.
    # Continuant on shell order 3,2,1,0,aux. Off-diagonal products 6,8,6,g^2.
    def poly(t):
        p, q = 1, t-4
        for diagonal, bond in ((5,6),(6,8),(7,6),(4,F(1,25))):
            p, q = q, (t-diagonal)*q-bond*p
        return q
    def integer(t):
        return 25*t**5-650*t**4+6174*t**3-26335*t**2+48740*t-27948
    for t in range(6):
        require(25*poly(t) == integer(t), "radial polynomial")
    roots = []
    for lo,hi in ((0,1),(3,4),(4,5),(7,8),(10,11)):
        require(integer(lo)*integer(hi)<0, "root bracket")
        for _ in range(48):
            mid = (F(lo)+hi)/2
            if integer(lo)*integer(mid)<0:
                hi = mid
            else:
                lo = mid
        roots.append(sqrt(float(mid)))
    print("Radial frequencies, g=1/5:", *(f"{v:.10f}" for v in roots))


def run(eps, g, n, reduced=True, nonlinear=True):
    # Starting displacement eps*(s+d), zero velocities and unexcited oscillator.
    nbr = rows if reduced else N
    ids = rep if reduced else range(27)
    center = label[C] if reduced else C
    sizes = mass if reduced else [1]*27
    dt = pi/n
    x = [eps*(bright[i]+dark[i]) for i in ids]+[0.]
    v = [0.]*len(x)
    def energy(x,v):
        total = v[-1]**2+4*x[-1]**2+2*g*x[center]*x[-1]
        for i,row in enumerate(nbr):
            z = x[i]**2
            total += sizes[i]*(v[i]**2+(z*(z-1)**2 if nonlinear else z)
                               +0.5*sum((x[i]-x[j])**2 for j in row))
        return total/2
    def force(x):
        f = []
        for i,row in enumerate(nbr):
            u = x[i]
            grad = u*(u*u-1)*(3*u*u-1) if nonlinear else u
            f.append(sum(x[j]-u for j in row)-grad)
        f[center] -= g*x[-1]
        return f+[-4*x[-1]-g*x[center]]
    e0 = energy(x,v)
    peak = 0.
    a = force(x)
    for _ in range(n):
        x = [u+dt*(z+dt*b/2) for u,z,b in zip(x,v,a)]
        b = force(x)
        v = [z+dt*(j+k)/2 for z,j,k in zip(v,a,b)]
        a = b
        peak = max(peak, abs(energy(x,v)/e0-1))
    if reduced:
        x = [x[i] for i in label]+[x[-1]]
        v = [v[i] for i in label]+[v[-1]]
    z = [u+0.5j*y for u,y in zip(x[:-1],v[:-1])]
    zs, zd = (dot(b,z)/weight for b in (bright,dark))
    return phase(zd/zs), abs(zd/zs), peak, x+v


def curvature():
    # Project instantaneous Hessian on the three orthonormal axial modes.
    h = [[2-3*x[i]**2 for x in X] for i in range(3)]
    def reduced(eps):
        diag = [4-12*(eps*u)**2+15*(eps*u)**4 for u in
                (a+b for a,b in zip(bright,dark))]
        return [[sum(a*b*t for a,b,t in zip(v,w,diag))/54 for v in h] for w in h]
    require(reduced(0) == [[4*int(i==j) for j in range(3)] for i in range(3)],
            "vacuum degeneracy")
    k = reduced(1)
    a,b,c,d = k[0][0],k[0][1],k[1][1],k[1][2]
    require(abs(k[0][2]-b)+abs(k[2][2]-c)<1e-13, "transverse exchange")
    disc = sqrt((a-c-d)**2+8*b*b)
    vals = sorted([c-d, (a+c+d-disc)/2, (a+c+d+disc)/2])
    require(3.68<vals[0]<3.69 and 3.81<vals[1]<3.82 and 3.83<vals[2]<3.84,
            "nonlinear projected curvature")
    print("Projected initial curvatures:", *(f"{x:.9f}" for x in vals))


def cubic_check():
    # Evaluate sum (d-s)(s+d)^3 / w in Q[sqrt(2)] with integer numerators.
    # s_i = a/54, d_i = sqrt(2)*b/54.
    rational = radical = 0
    for x,y,z in X:
        a = 6-3*(x*x+y*y+z*z)
        a *= 2
        b = 3*(y*y+z*z-2*x*x)
        # (d^2-s^2)*(s+d)^2
        rational += (2*b*b-a*a)*(a*a+2*b*b)
        radical += (2*b*b-a*a)*2*a*b
    factor = F(9,2*54**4)
    require((factor*rational,factor*radical) == (F(-1,486),F(-1,243)),
            "exact cubic projection")


def main():
    cubic_check()
    curvature()
    spectral()
    require(mass == [1,4,4,2,8,8], "orbit weights")
    for i,r in enumerate(label):
        require(sorted(label[j] for j in N[i]) == sorted(rows[r]), "orbit mismatch")
    # First nonzero phase after one linear period, complex coordinate x+i*v/2.
    cube = [(a+b)**3 for a,b in zip(bright,dark)]
    diff = (dot(dark,cube)-dot(bright,cube))/weight
    require(abs(diff+(1+2*sqrt(2))/486)<1e-14, "cubic coefficient")
    coefficient = 3*pi*diff/4
    require(abs(run(1,0,512,nonlinear=False)[0])<1e-12, "free linear phase")
    print(f"Small-amplitude phase coefficient {coefficient:.10f}")
    print("g eps phase_rad contrast_norm_ratio max_rel_energy_drift")
    for g in (0,0.2):
        for eps in (0.25,0.5,1.0,2.0):
            coarse = run(eps,g,1024)
            fine = run(eps,g,2048)
            full = run(eps,g,2048,False)
            require(max(abs(x-y) for x,y in zip(full[3],fine[3]))<1e-11, "full state")
            require(fine[2]<5e-6 and 3.8<coarse[2]/fine[2]<4.2, "energy convergence")
            require(abs(coarse[0]-fine[0])<1e-5, "phase convergence")
            print(g, eps, f"{fine[0]:+.9f} {fine[1]:.9f} {fine[2]:.3e}")
    for eps in (1/16,1/32):
        ratio = run(eps,0,2048)[0]/eps**2
        require(abs(ratio-coefficient)<0.001*abs(coefficient), "amplitude limit")
    print("PASS | 27+1 vs 6+1 | no external drive | frequency and phase controls")


if __name__ == "__main__":
    main()
