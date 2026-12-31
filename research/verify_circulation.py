"""Finite open Gamma27. Exact checks for CIRCULATION.md with SymPy."""
from itertools import combinations
import sympy as sp
from verify_kscsl import X, C, lap, edges

R = sp.Rational
plane = [p[:2] for p in X if p[2]==0]
J = sp.Matrix([[0,-1],[1,0]])


def f(s):
    return (s-1)*(3*s-1)


def instability(s, orientation, w2, transverse):
    # Real and imaginary components interleaved. The z path is separated exactly.
    H = sp.zeros(18)
    for i,(x,y) in enumerate(plane):
        u = sp.Matrix([x,orientation*y])
        r = s*u.dot(u)
        H[2*i:2*i+2,2*i:2*i+2] = ((transverse+f(r)-w2)*sp.eye(2)
                                    + s*(12*r-8)*u*u.T)
        for j,(a,b) in enumerate(plane):
            if abs(a-x)+abs(b-y)==1:
                for k in (0,1):
                    H[2*i+k,2*i+k] += 1
                    H[2*i+k,2*j+k] -= 1
    # Time variable tau = omega t
    K = sp.diag(*([J]*9))
    A = sp.zeros(18).row_join(sp.eye(18)).col_join((-H/w2).row_join(-2*K))
    p = A.charpoly('l').as_poly()
    if orientation:
        z = p.gen
        g = sp.Poly(58564*z**8+984940*z**6+4176073*z**4+3417876*z**2-746496,z)
        assert p.rem(g).is_zero and g.eval(0)<0<g.eval(1)
    assert p.count_roots(0,sp.oo) > int(p.eval(0)==0)


def test(s, orientation, w2, energy, transverse):
    x = [a for a,b,c in X]
    y = [orientation*b for a,b,c in X]
    r = [s*(a*a+b*b) for a,b in zip(x,y)]
    for v in x,y:
        assert all(g+(f(t)-w2)*u==0 for g,t,u in zip(lap(v),r,v))
    triples = [t for t in combinations(set(range(27))-{C},3)
               if all(sum(X[i][k] for i in t)==0 for k in range(3))]
    assert len(triples)==44 and all(sum(v[i] for i in t)==0 for t in triples for v in (x,y))
    kinetic_and_local = sum(t*(w2+(t-1)**2) for t in r)
    gradient = s*sum((v[i]-v[j])**2 for i,j in edges for v in (x,y))
    assert (kinetic_and_local+gradient)/2 == energy
    flux = [s*(x[i]*y[j]-x[j]*y[i]) for i,j in edges]
    divergence = [0]*27
    for (i,j),q in zip(edges,flux):
        divergence[i]+=q
        divergence[j]-=q
    assert not any(divergence)
    if orientation:
        assert set(flux)=={-s,0,s}
        for z in (-1,0,1):
            active = [(i,j) for (i,j),q in zip(edges,flux) if q and X[i][2]==z]
            assert len(active)==8 and all(X[j][2]==z for i,j in active)
            assert all(sum(i in e for e in active)==2 for i in range(27) if X[i][2]==z and r[i])
    else:
        assert not any(flux)
    instability(s,orientation,w2,transverse)
    print('s, orientation, omega^2, energy, growing mode:',s,orientation,w2,energy,True)
    return flux


def coupling():
    # Project onto the real orthonormal F. T T^T = I removes the 4D frame.
    F = sp.Matrix(X)/sp.sqrt(18)
    c = sp.eye(27)[:,C]
    w = sp.Matrix([1,3,9])/sp.sqrt(91)
    b,g = sp.symbols('b g',real=True)
    U = g*c*w.T+b*F
    for orientation in (1,-1):
        a = R(2,3)*sp.Matrix([1,orientation*sp.I,0])
        v = sp.Matrix(X)*a
        assert F.T*U==b*sp.eye(3)
        assert (c.T*U*U.T*v)[0].expand() == (g*b*sp.sqrt(18)*w.dot(a)).expand()
        assert w.dot(a)!=0
        assert sp.simplify(18*sp.Abs(w.dot(a))**2/24**2)==R(5,3276)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    assert lap([p[2] for p in X])==[p[2] for p in X]
    test(R(1,3),0,sp.Integer(1),R(22,3),1)
    test(sp.Integer(1),0,sp.Integer(1),sp.Integer(18),0)
    plus,minus = [test(R(4,9),k,R(22,27),R(416,27),0) for k in (1,-1)]
    assert all(a==-b for a,b in zip(plus,minus))
    coupling()
    print('Central fourth derivative coefficient checked')
