"""Gamma27: exact transfer identity, numerical flow and mass consistency controls."""
from fractions import Fraction as F
from math import atan2, cos, isclose, pi, sqrt
from verify_kscsl import X, N, C


def require(ok, label):
    if not ok:
        raise ValueError(label)


def near(x, y):
    require(isclose(x, y, rel_tol=2e-12, abs_tol=2e-13), (x, y))


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def project(v):
    # Spectral filter of the actual open graph, including its odd mode.
    v = list(map(F, v))
    for k in (0, 1, 2, 4, 5, 6, 7, 9):
        v = [(sum(v[i]-v[j] for j in row)-k*v[i])/(3-k)
             for i, row in enumerate(N)]
    return v


def delta(i):
    return [int(j == i) for j in range(len(X))]


def exact():
    h = [[2-3*x[i]**2 for x in X] for i in range(3)]
    odd = [a*b*c for a,b,c in X]
    require(project(odd) == odd and odd[C] == 0, "odd eigenmode")
    center = project(delta(C))
    gain = dot(center, center)
    pairs = []
    for axis in range(3):
        v = [int(i in N[C] and x[axis] != 0) for i,x in enumerate(X)]
        require(sum(v) == 2 and dot(odd, v) == 0, "pair support")
        dipole = [x[axis]*on for x,on in zip(X,v)]
        require(not any(project(dipole)), "antisymmetric pair")
        pairs.append(project(v))
    # Contrasts of the three two-end probes, still without 1/sqrt(2).
    mean = [sum(row)/3 for row in zip(*pairs)]
    d = [[m-x for m,x in zip(mean,v)] for v in pairs]
    for i in range(3):
        require(dot(center, d[i]) == 0 and dot(d[i], d[i])/2 == gain, "balance")
        for j in range(3):
            require(dot(d[i],d[j])/2 == gain*(1 if i == j else F(-1,2)), "Gram")
    # J0 = sqrt(3)*J. Compression of B J B^T between normalised h_i.
    # B columns are pairs / sqrt(2), h_i have norm sqrt(54).
    j0 = [[0,1,-1],[-1,0,1],[1,-1,0]]
    u = [[dot(row,v) for v in pairs] for row in h]
    a = [[sum(u[i][k]*j0[k][l]*u[j][l] for k in range(3) for l in range(3))
          / (2*dot(h[i],h[i])) for j in range(3)] for i in range(3)]
    require(a == [[F(x,3) for x in row] for row in j0], "direct port control")
    # H=P3 |C><C| P3 on the full graph, with exact eigenpair and nullspace.
    require([center[C]*x for x in center] == [gain*x for x in center], "bright")
    require(all(v[C] == 0 for v in d), "dark")
    bare = [gain*x for x in delta(C)]
    require(project(bare) != bare, "bare pulse mixes sectors")
    require(sum((x-y)**2 for x,y in zip(bare,project(bare))) == gain**2*(1-gain),
            "exact unfiltered leakage")
    require(gain == F(2,9), "central weight")
    # Take the unforced phi^6 gradient outside the three-mode space.
    z = [F(x,4) for x in h[0]]
    force = [x*(x*x-1)*(3*x*x-1) for x in z]
    require(sum(force) == F(-1323,512) and project(force) != force, "leakage")
    return gain, center, d[0], h, j0


def evolve(c, initial, duration):
    # Independent RK4 vs. the analytic orbit. No input from lepton masses.
    def rhs(v):
        return [(-1j*v[C])*x for x in c]
    def add(v, k, step):
        return [x+step*y for x,y in zip(v,k)]
    v = initial[:]
    dt = duration/128
    for _ in range(128):
        p = rhs(v)
        q = rhs(add(v,p,dt/2))
        r = rhs(add(v,q,dt/2))
        s = rhs(add(v,r,dt))
        v = add(v,[x+2*y+2*z+t for x,y,z,t in zip(p,q,r,s)],dt/6)
    return v


def read(v):
    t,e,m = v
    require(min(v) > 0, "positive square-root branch")
    return dot(v,v)/sum(v)**2, atan2(sqrt(3)*(m-e), 2*t-e-m)


def main():
    gain, c, d, h, j0 = exact()
    bright = list(map(float,c))
    s = [dot(row,c) for row in h]
    contrast = [dot(row,d)/sqrt(2) for row in h]
    quadrature = [dot(row,contrast)/sqrt(3) for row in j0]
    for strength in (1, 1/sqrt(2)):
        initial = [x+strength*float(y)/sqrt(2) for x,y in zip(bright,d)]
        for duration in (-1, 0, 0.5, 1):
            state = evolve(bright,initial,duration)
            near(sum(abs(x)**2 for x in state),dot(initial,initial))
            # Relative phase of the contrast in the central reference frame.
            ref = state[C]/float(gain)
            amp = dot(d,state)/float(gain)/sqrt(2)/ref
            v = [float(x)+amp.real*y+amp.imag*z for x,y,z in zip(s,contrast,quadrature)]
            theta = float(gain)*duration
            for i,x in enumerate(v):
                near(x,2*(1+strength*sqrt(2)*cos(theta+2*pi*i/3)))
            q, angle = read(v)
            near(q,(1+strength**2)/3)
            near(angle,theta)
            if strength == 1 and duration == 1:
                t,e,m = v
                prediction = [(m/e)**2, (t/e)**2]
            if strength == 1 and duration == -1:
                backward = v
    near(backward[1],m)
    near(backward[2],e)
    print("Gamma27 PASS | central phase per unit pulse", gain, "| 8 flow tests")
    print("unit pulse mu/e, tau/e:", *(f"{x:.9f}" for x in prediction))
    # Independent inputs from relations 4 and 5, only after the forward pass.
    mu = F(207)-F(6,26)
    tau = F(27*128+21)+F(6,26)
    b = (1+mu+tau)/4
    require((b*b+mu*tau-mu-tau)**2 != 4*(b+1)**2*mu*tau, "radical test")
    q, theta = read([sqrt(tau),1,sqrt(mu)])
    print(f"rows 4-5: Q={q:.12f}, angle={theta:.12f} rad")
    print("unit pulse minus rows 4-5:", *(f"{x-y:+.9f}" for x,y in zip(prediction,(mu,tau))))


if __name__ == "__main__":
    main()
