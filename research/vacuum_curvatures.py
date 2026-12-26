"""K-SCSL Layer 2: vacuum contrasts, port experiment and Koide consistency.
Run with Python 3 and NumPy, without -O. No fitted inputs or fraction search.
"""
from fractions import Fraction as Q
import numpy as np


def check(x, y):
    np.testing.assert_allclose(x, y, atol=2e-12, rtol=2e-12)


X = np.indices((3, 3, 3)).reshape(3, -1).T - 1
n = len(X)
I = np.eye(n, dtype=int)
shell = (X*X).sum(axis=1)
c = (shell == 0).astype(int)
P6, P12, P8 = [np.diag((shell == i).astype(int)) for i in (1, 2, 3)]
boundary = I - np.outer(c, c)
twice_odd = I - I[::-1]
adj = (np.abs(X[:, None]-X[None, :]).sum(axis=2) == 1).astype(int)
L = np.diag(adj.sum(axis=1)) - adj


def tr(P, A):
    return int(np.trace(P @ A))


def ratios(A):
    return (Q(tr(P6, A), tr(boundary, A)),
            Q(tr(twice_odd, A), 2*tr(P12, A)))


def contrast():
    # Exact coefficients of the affine traces. Odd projector stored doubled.
    assert adj.sum() == 108
    assert [tr(p, L) for p in (P6, boundary, twice_odd, P12)] == [30, 102, 102, 48]
    assert [tr(p, I) for p in (P6, boundary, twice_odd, P12)] == [6, 26, 26, 12]
    for speed2, mu2 in [(0, 1), (1, 1), (7, 3)]:
        H0 = speed2*L + mu2*I
        H1 = speed2*L + 4*mu2*I
        K = H1-H0
        assert np.array_equal(K, 3*mu2*I)
        t = Q(speed2, mu2)
        assert ratios(H1) == ((24+30*t)/(104+102*t), (52+51*t)/(48+48*t))
        assert ratios(K) == (Q(6, 26), Q(13, 12))
        assert ratios(H1)[0]*ratios(H1)[1] == Q(1, 4)+t/(16*(1+t))
        assert ratios(K)[0]*ratios(K)[1] == Q(1, 4)
        # Exact finite-step background subtraction, including the quartic remainder.
        v = (X[:, 0]+2*X[:, 1]+c).astype(object)
        eps = Q(1, 7)
        def potential(y):
            return (speed2*(y @ L.astype(object) @ y)
                    + mu2*sum(z*z*(z*z-1)**2 for z in y))/2
        def second(s):
            y = np.full(n, Q(s), dtype=object)
            return (potential(y+v*eps)+potential(y-v*eps)-2*potential(y))/eps**2
        assert second(1)-second(0) == v @ K @ v + 15*mu2*eps**2*sum(v**4)
    assert ratios(L+4*I) == (Q(27, 103), Q(103, 96))
    print("contrast:", *ratios(K), "full at t=1:", *ratios(L+4*I))
    return ratios(K)


def shell_gap(direction):
    # The chosen orientation corresponds to a pair of tetrahedral labels.
    # In the labelled core X:ij touches E:-:ij and E:+:complement(ij).
    vertices = X[(shell == 3) & (X.prod(axis=1) == 1)]
    pair = np.flatnonzero(vertices @ direction == 1)
    other = np.flatnonzero(vertices @ direction == -1)
    assert len(pair) == len(other) == 2
    assert np.array_equal(vertices[pair].sum(axis=0), 2*direction)
    x, e, v = np.eye(3, dtype=int)
    rows = [x]
    for endpoints in (pair, other):
        rows.append(e-x)
        rows.extend(v-e for _ in endpoints)
    B = np.array(rows)
    A = B.T @ B
    d = np.bincount(shell)[1:]
    assert A[0, 2] == 0 and np.array_equal(2*A.diagonal(), d)
    delta2 = sum(Q(int(A[i, j])**2, int(d[i]*d[j])) for i, j in [(0, 1), (1, 2)])
    D = np.diag(1/np.sqrt(d))
    check(np.linalg.eigvalsh(D @ A @ D), .5 + np.sqrt(float(delta2))*np.arange(-1, 2))
    return delta2


def interface():
    # Reconstruct G as in pleroma.py. Avoid importing its simulation loop.
    w = np.array([1., 3., 9.])/np.sqrt(91)
    h = np.array([1., -1., 0., 0.]) - np.r_[w, 1.]
    T = (np.eye(4) - 2*np.outer(h, h)/(h@h))[:3]
    F = X/np.sqrt(18)
    g, b = .3, .2
    G = (g*np.outer(c, w) + b*F) @ T
    check(T @ T.T, np.eye(3))
    check(L @ F, F)
    assert np.array_equal(L @ X, X)
    # Exact central spectral projector from integer polynomial interpolation.
    levels = (0, 1, 2, 3, 4, 5, 6, 7, 9)
    check(np.unique(np.rint(np.linalg.eigvalsh(L))), levels)
    M, d = I.copy(), 1
    for level in levels:
        if level != 3:
            M = M @ (L-level*I)
            d *= 3-level
    assert np.array_equal(M @ M, d*M) and np.array_equal(L @ M, 3*M)
    assert np.array_equal(M @ X, np.zeros_like(X))
    weight = Q(int(c @ M @ c), d)
    signal = G @ T.T @ w
    check(M @ signal/d, g*(M @ c)/d)
    check(np.linalg.norm(M @ signal/d)**2 / (c @ signal)**2, float(weight))
    # G alone addresses a dipole. Keep its positive end as a detector choice.
    for u in X[shell == 1]:
        dipole = P6 @ G @ T.T @ u
        check(dipole, b/np.sqrt(18)*(P6 @ X @ u))
        positive = np.maximum(dipole, 0)
        selector = np.outer(positive, positive)/(positive @ positive)
        check(selector, np.diag(np.all(X == u, axis=1).astype(int)))
        gap2 = shell_gap(X[np.argmax(positive)])
        assert gap2 == weight == Q(int(P6.trace()), n) == Q(2, 9)
    # Same Schur self-energy at both externally maintained backgrounds.
    sigma = G @ G.T/3
    check((L+4*I-sigma)-(L+I-sigma), 3*I)
    print("six ports: squared gap = central weight =", weight)
    return weight


def table(r, h, phase):
    # The integer baselines, signs and physical readouts are author inputs.
    mu = Q(207)-r
    tau = Q(27*128+21)+r
    assert (mu, tau) == (Q(2688, 13), Q(45204, 13))
    assert mu+tau == 3684
    cmb = Q(182*10, n)
    assert cmb == Q(1820, 27) and cmb*h == Q(5915, 81)
    # Row 8: separate arithmetic check of the specified rule.
    assert Q(1, 8)-Q(1, 9*16) == Q(17, 144)
    # Necessary algebraic condition for Q_K = 2/3, using squared radicals.
    D = (1+mu+tau)/4
    assert (D**2+mu*tau-mu-tau)**2 != 4*(D+1)**2*mu*tau
    roots = np.sqrt([1., float(mu), float(tau)])
    e, m, t = roots
    koide = (roots @ roots)/roots.sum()**2
    theta = np.arctan2(np.sqrt(3)*(m-e), 2*t-e-m)
    rho = np.sqrt(2*(3*koide-1))
    angles = theta + 2*np.pi*np.array([1, 2, 0])/3
    check(roots.mean()*(1+rho*np.cos(angles)), roots)
    print("mass ratios:", mu, tau, "Hubble readings:", cmb, cmb*h)
    print(f"Koide Q={koide:.12f}, theta={theta:.12f} rad")
    print(f"dQ={koide-2/3:+.10e}, dtheta={theta-float(phase):+.10e} rad")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable exact checks.")
    table(*contrast(), interface())
    print("PASS: operator identities and separate mass consistency test")
