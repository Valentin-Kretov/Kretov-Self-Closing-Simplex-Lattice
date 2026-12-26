"""K-SCSL section 10. Run with Python 3 and NumPy, without -O.
Exact stationary oscillator covariance (no sampling), symmetry tests and
dimensionless forward templates. No observational data or fitted constants.
"""
from fractions import Fraction
import numpy as np


def check(a, b, tol=2e-11):
    np.testing.assert_allclose(a, b, atol=tol, rtol=tol)


def graph(planar, defect=0., offset=0):
    # Both detectors are ordinary graph sites. No extra central component.
    if planar:
        X = np.indices((3, 9)).reshape(2, -1).T - [1, 4]
        steps = np.array([[1, 0], [0, 1], [1, 1]])
    else:
        X = np.indices((3, 3, 3)).reshape(3, -1).T - 1
        steps = np.eye(3, dtype=int)
    I = np.eye(len(X))
    def site(x):
        return I[np.flatnonzero(np.all(X == x, axis=1)).item()]
    origin = np.array([0, offset]) if planar else np.zeros(3, dtype=int)
    c = site(origin)
    L = np.zeros_like(I)
    for u in steps:
        for x in X:
            if np.any(np.all(X == x+u, axis=1)):
                d = site(x)-site(x+u)
                L += np.outer(d, d)
    assert round(np.trace(L)/2) == (58 if planar else 54)
    a = np.column_stack([site(origin+u) for u in steps])
    b = np.column_stack([site(origin-u) for u in steps])
    assert c @ L @ c == 6
    v = c-a[:, 0]
    L -= defect*np.outer(v, v)
    if defect == 0 and not offset:
        check(L[::-1, ::-1], L)
        check(a[::-1], b)
    return I+L, c, (a-b)/np.sqrt(2), (a+b)/np.sqrt(2)


def covariance(H, B, gamma=.4):
    # dx=v dt, dv=(-H x-gamma v)dt+B dW. Modal stationary Lyapunov solution.
    k, U = np.linalg.eigh(H)
    assert k.min() > 0 and gamma > 0
    i, j = k[:, None], k[None, :]
    b = U.T @ B
    xx = 2*gamma*(b @ b.T)/((i-j)**2 + 2*gamma**2*(i+j))
    xv = (i-j)*xx/(2*gamma)
    vv = (i+j)*xx/2
    P = np.block([[xx, xv], [xv.T, vv]])
    O, I = np.zeros_like(H), np.eye(len(H))
    A = np.block([[O, I], [-np.diag(k), -gamma*I]])
    D = np.block([[O, O], [O, b@b.T]])
    check(A@P + P@A.T + D, 0.)
    assert np.linalg.eigvalsh(P).min() > -1e-11
    return U @ xx @ U.T


def oscillator_test():
    for planar in (False, True):
        for defect in (0., .1):
            H, c, odd, even = graph(planar, defect)
            z = 1.1**2 + .4j*1.1
            resp = np.linalg.solve(H-z*np.eye(27), c)
            if not defect:
                check(resp @ odd, 0.)
                if not planar:
                    rc = sum(n/(1+l-z) for l, n in zip((0,3,6,9),(1,6,12,8)))/27
                    check(c @ resp, rc)
            Vo = c @ covariance(H, odd) @ c
            Ve = c @ covariance(H, even) @ c
            Vi = c @ covariance(H, np.column_stack([odd, even])/np.sqrt(2)) @ c
            check(Vi, (Vo+Ve)/2)
            if not defect:
                check(Vo, 0.)
            else:
                assert Vo > 0
            eps = .01
            # Independent even leakage, not a phase-locked amplitude imbalance.
            B = np.column_stack([odd, eps*even])/np.sqrt(1+eps**2)
            check(np.sum(B**2), 3.)
            V = c @ covariance(H, B) @ c
            check(V, (Vo+eps**2*Ve)/(1+eps**2))
            if not defect:
                check(V/Vi, 2*eps**2/(1+eps**2))
            print("plane" if planar else "cube", f"defect={defect:.1f}",
                  f"odd={Vo:.8e} independent={Vi:.8e} leak={V:.8e} ratio={V/Vi:.8e}")
    H, c, odd, even = graph(True, offset=1)
    shifted = c @ covariance(H, odd) @ c
    assert shifted > 0
    print(f"planar off-center readout: odd={shifted:.8e}")
    # Section 5: the simultaneous central and dipole coupling mixes parity.
    H, c, odd, _ = graph(False)
    X = np.indices((3, 3, 3)).reshape(3, -1).T-1
    w = np.array([1., 3., 9.])/np.sqrt(91)
    h = np.array([1., -1., 0., 0.])-np.r_[w, 1.]
    T = (np.eye(4)-2*np.outer(h, h)/(h@h))[:3]
    for g, b in ((.3, 0.), (0., .2), (.3, .2)):
        G = (g*np.outer(c, w)+b*X/np.sqrt(18)) @ T
        M = np.block([[H, G], [G.T, 3*np.eye(4)]])
        V = covariance(M, np.vstack([odd, np.zeros((4, 3))]))[13, 13]
        if g*b:
            assert V > 1e-12
        else:
            check(V, 0.)
        print(f"coupled g={g} b={b} odd={V:.8e}")


def kernel(x, y):
    # Two-point templates, with rotational averages removed.
    dot = x@y
    P2, P3 = (3*dot**2-1)/2, (5*dot**3-3*dot)/2
    return np.array([(x*x)@(y*y)-1/3-4*P2/15, 105*x.prod()*y.prod()-P3])


def cross23(x, y):
    # Quadrupole at x, octupole at y, symmetrized. Odd under inversion.
    def term(a, b):
        return (np.roll(a, 1)*np.roll(a, -1)) @ (b*(5*b*b-3))
    return term(x, y) + term(y, x)


def harmonic_test():
    eye = np.eye(3)
    perms = [eye[[i, j, 3-i-j]] for i in range(3) for j in range(3) if i != j]
    signs = 2*np.indices((2, 2, 2)).reshape(3, -1).T-1
    Oh = [p*s for p in perms for s in signs]
    Td = [g for g in Oh if np.prod(g.sum(axis=0)) == 1]
    assert (len(Oh), len(Td)) == (48, 24)
    def harmonics(x):
        a,b,c = x
        return (np.array([a*a-b*b, 3*c*c-1, a*b, b*c, c*a]),
                np.r_[x*(5*x*x-3), x*(np.roll(x,1)**2-np.roll(x,2)**2), a*b*c])
    for seed in ([1.,2.,3.], [2.,-3.,5.], [1.,0.,0.]):
        x, y = seed/np.linalg.norm(seed), np.array([2.,1.,-2.])/3
        for group in (Oh, Td):
            vals = [harmonics(g@x) for g in group]
            check(np.mean([v[0] for v in vals], axis=0), 0.)
            target = np.zeros(7)
            if len(group) == 24:
                target[-1] = x.prod()
            check(np.mean([v[1] for v in vals], axis=0), target)
            for g in group:
                check(kernel(g@x, g@y), kernel(x,y))
                check(cross23(g@x, g@y), np.prod(g.sum(axis=0))*cross23(x,y))
    assert abs(cross23(np.array([1.,2.,3.])/np.sqrt(14), y)) > .01
    def angles(v):
        V = v/np.linalg.norm(v, axis=1)[:,None]
        dots = (V@V.T)[np.triu_indices(len(V), 1)]
        return np.unique(np.round(np.degrees(np.arccos(np.clip(np.round(dots,14),-1,1))), 8))
    edge = np.indices((3,3,3)).reshape(3,-1).T-1
    edge = edge[(edge*edge).sum(axis=1)==2]
    tet = signs[signs.prod(axis=1)==1]
    check(angles(edge), [60,90,120,180])
    check(angles(eye), [90])
    check(angles(tet), [109.47122063])
    check(angles(signs), [70.52877937,109.47122063,180])
    print("CMB: 48 Oh and 24 Td transformations; edge and vertex angles", angles(edge), angles(signs))


def growth(u, seed, delay=0.):
    """Fraction of saturation, for u>=0. Delay uses units of the growth time."""
    if not (0 <= seed < 1 and delay >= 0 and np.all(np.asarray(u) >= 0)):
        raise ValueError("outside the growth template domain")
    return seed-(1-seed)*np.expm1(-np.maximum(np.asarray(u)-delay, 0.))


def muon(amplitude):
    """Return delta a_mu and delta(g_mu-2) for an externally supplied amplitude."""
    r = Fraction(6, 26)
    return amplitude*r, 2*amplitude*r


def template_test():
    u = np.array([0., .5, 1., 2., 4.])
    y = growth(u, .2)
    ctrl = growth(u, 0., .5)
    check(y[0], .2)
    check(ctrl[:2], 0.)
    assert np.all(np.diff(y)>0) and np.all(ctrl<y) and np.all(y<1)
    check(growth(50., .2), 1.)
    check(growth(0., 0.), 0.)
    assert muon(1) == (Fraction(3, 13), Fraction(6, 13))
    assert muon(0) == (0, 0)
    print("illustrative growth:", y, "control:", ctrl)
    print("muon response per unit amplitude:", *muon(1))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    oscillator_test()
    harmonic_test()
    template_test()
    print("PASS: model checks only; no observational fit")
