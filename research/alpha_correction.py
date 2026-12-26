"""K-SCSL Layer 2: static reciprocal energy traces. Run without python -O.

Only NumPy and fractions. No alpha input. No parameter or fraction search.
The rational result is conditional on the channel spaces and trace measure.
"""
from fractions import Fraction as Q
import numpy as np


def check(x, y):
    np.testing.assert_allclose(x, y, atol=2e-12, rtol=2e-11)


def simplex(n):
    """Helmert basis for the centered vertex space of the complete graph."""
    S = np.zeros((n, n - 1))
    for j in range(1, n):
        S[:j, j - 1] = 1
        S[j, j - 1] = -j
        S[:, j - 1] /= np.sqrt(j * (j + 1))
    L = n * np.eye(n) - np.ones((n, n))
    check(S.T @ S, np.eye(n - 1))
    check(S @ S.T, L / n)
    check(S.T @ L @ S, n * np.eye(n - 1))
    return S, L


def static_test():
    # Coordinates and G from pleroma.py. Rebuild here to avoid its time loop.
    X = np.indices((3, 3, 3)).reshape(3, -1).T - 1
    n, axes = X.shape
    c = (np.sum(X**2, axis=1) == 0).astype(float)
    P6 = np.diag((np.sum(X**2, axis=1) == 1).astype(int))
    ports = np.eye(n)[:, np.diag(P6).astype(bool)]
    check(ports @ ports.T, P6)
    R = X.T @ ports / np.sqrt(2)
    check(R @ R.T, np.eye(axes))
    F = X / np.sqrt(np.sum(X[:, 0]**2))
    w = np.array([1., 3., 9.]) / np.sqrt(91)
    h = np.array([1., -1., 0., 0.]) - np.r_[w, 1.]
    T = (np.eye(4) - 2 * np.outer(h, h) / (h @ h))[:axes]
    check(T @ T.T, np.eye(axes))
    adj = (np.abs(X[:, None] - X[None, :]).sum(axis=2) == 1).astype(int)
    L = np.diag(adj.sum(axis=1)) - adj
    check(L @ F, F)
    check(c @ F, 0)
    # Dimensionless example. These values affect both traces, not their ratio.
    mu2 = speed2 = m4sq = m5sq = Q(1)
    g, b, k4, k5, tau = Q(3, 10), Q(1, 5), Q(2, 5), Q(1, 3), Q(1, 2)
    S4, L5 = simplex(5)
    S5, L6 = simplex(6)
    d = S5.shape[1]
    K4 = float(m4sq)*np.eye(4) + float(k4)*S4.T @ L5 @ S4
    K5 = float(m5sq)*np.eye(d) + float(k5)*S5.T @ L6 @ S5
    a = m4sq + len(L5)*k4
    nu = m5sq + len(L6)*k5
    check(K4, float(a)*np.eye(4))
    check(K5, float(nu)*np.eye(d))
    # Coisometry V^tensor5 -> V^tensor3, with two unit contractions.
    e = np.ones(d)/np.sqrt(d)
    states = d**axes
    projection = np.kron(np.eye(states), np.kron(e, e)[None, :])
    check(projection @ projection.T, np.eye(states))
    s = np.kron(np.kron(e, e), e)
    check(projection @ np.kron(s, np.kron(e, e)), s)
    B = float(tau) * T.T @ np.kron(R, s[None, :])
    m = B.shape[1]
    assert m == states * int(P6.trace())
    check(B @ B.T, float(tau**2)*T.T @ T)
    G = (float(g)*np.outer(c, w) + float(b)*F) @ T
    H = float(mu2)*np.eye(n) + float(speed2)*L
    rc = sum(Q(multiplicity)/(mu2 + level*speed2)
             for level, multiplicity in zip((0, 3, 6, 9), (1, 6, 12, 8))) / n
    check(c @ np.linalg.solve(H, c), float(rc))
    transverse = b**2 / (mu2 + speed2)
    longitudinal = transverse + g**2 * rc
    lam = (transverse, transverse, longitudinal)
    D4 = K4 - G.T @ np.linalg.solve(H, G)
    check(np.linalg.eigvalsh(D4), sorted(float(a-x) for x in (*lam, Q(0))))
    dressed = D4 - B @ B.T / float(nu)
    assert min(a-x-tau**2/nu for x in lam) > 0
    assert np.linalg.eigvalsh(dressed)[0] > 0

    # Eliminate q. E^{-1} is evaluated exactly on the row space of B.
    A = H - G @ np.linalg.solve(K4, G.T)
    C = G @ np.linalg.solve(K4, B)
    E = float(nu)*np.eye(m) - B.T @ np.linalg.solve(K4, B)
    CEinv = C / float(nu-tau**2/a)
    check(CEinv @ E, C)
    delta3 = CEinv @ C.T
    delta5 = C.T @ np.linalg.solve(A, C)
    # Verify both elimination orders, including the original D4(0).
    check(A-delta3, H-G @ np.linalg.solve(K4-B @ B.T/float(nu), G.T))
    check(E-delta5, float(nu)*np.eye(m)-B.T @ np.linalg.solve(D4, B))
    tr3 = np.trace(np.linalg.solve(A, delta3))
    tr5 = np.trace(np.linalg.solve(E, delta5))
    # Independent exact calculation of the common trace, before normalization.
    weights = [x*tau**2/((a-x)*(a*nu-tau**2)) for x in lam]
    assert all(0 < x < 1 for x in weights)
    total = sum(weights)
    check([tr3, tr5], [float(total)]*2)
    W = np.linalg.solve(np.linalg.cholesky(A), C) / np.sqrt(float(nu-tau**2/a))
    spectrum = np.linalg.eigvalsh(W @ W.T)
    check(spectrum[:-3], 0)
    check(spectrum[-3:], sorted(map(float, weights)))
    mean3, mean5 = total/n, total/m
    ratio = mean5/mean3
    assert ratio == Q(27, 750) == Q(9, 250)
    check((tr5/m)/(tr3/n), float(ratio))
    rank = np.linalg.matrix_rank(C)
    other_rank = np.linalg.matrix_rank(B.T @ np.linalg.solve(K4, G.T))
    assert rank == other_rank == 3
    active = (total/other_rank)/(total/rank)
    assert active == Q(1)
    check((tr5/other_rank)/(tr3/rank), float(active))
    print("cell, channels, rank:", n, m, rank)
    print("central resolvent:", rc, "common trace:", total)
    print("full-space ratio:", ratio, "active-mode ratio:", active)
    print("PASS: conditional trace identity; no electromagnetic calibration")


if __name__ == "__main__":
    static_test()
