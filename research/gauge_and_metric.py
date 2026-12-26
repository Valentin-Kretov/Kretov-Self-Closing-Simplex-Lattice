"""K-SCSL Layer 2, section 9. Python 3 + NumPy, no external data.

Global U(1) and velocity Verlet on one open cell; periodic Bloch dispersion
and a rotating condensate. Units for tests: a=c0=mu=1, K4=3 I.
Run without -O: python3 research/gauge_and_metric.py
"""
import numpy as np

X = np.indices((3, 3, 3)).reshape(3, -1).T - 1
n = len(X)
I = np.eye(n)
c = (np.sum(X**2, axis=1) == 0).astype(float)
F = X / np.sqrt(18)
w = np.array([1., 3., 9.]) / np.sqrt(91)
h = np.array([1., -1., 0., 0.]) - np.r_[w, 1.]
T = (np.eye(4) - 2*np.outer(h, h)/(h@h))[:3]
adj = (np.abs(X[:, None]-X[None, :]).sum(axis=2) == 1).astype(int)
L = np.diag(adj.sum(axis=1))-adj
K4 = 3*np.eye(4)
axes = np.array([[1., 0, 0], [1., 1, 0], [1., 1, 1]])
axes /= np.linalg.norm(axes, axis=1)[:, None]


def coupling(g, b):
    return (g*np.outer(c, w) + b*F) @ T


def check(x, y, tol=2e-11):
    np.testing.assert_allclose(x, y, atol=tol, rtol=tol)


def charge(y, p):
    return np.vdot(y, p).imag


def verlet(dt):
    G = coupling(.3, .2)
    M = np.block([[L, G], [G.T, K4]])

    def force(y):
        r = np.abs(y[:n])**2
        f = -M @ y
        f[:n] -= y[:n]*(r-1)*(3*r-1)
        return f

    def energy(y, p):
        r = np.abs(y[:n])**2
        return (np.vdot(p, p).real + np.vdot(y, M@y).real + (r@(r-1)**2))/2

    y = np.r_[.4*c + .12j*F@w, .25j*T.T@w]
    p = 1j*y
    Q0, E0 = charge(y, p), energy(y, p)
    Qc = charge(y[:n], p[:n])
    assert Q0 > 0
    z = np.exp(.73j)
    check(force(z*y), z*force(y))
    check(energy(z*y, z*p), E0)
    dq = charge(y[:n], force(y)[:n])
    check(dq, -np.vdot(y[:n], G@y[n:]).imag)
    check(dq, -charge(y[n:], force(y)[n:]))
    assert abs(dq) > .01
    err_q = err_e = transfer = 0.
    for _ in range(round(4/dt)):
        p += .5*dt*force(y)
        y += dt*p
        p += .5*dt*force(y)
        err_q = max(err_q, abs(charge(y, p)-Q0)/Q0)
        err_e = max(err_e, abs(energy(y, p)-E0)/E0)
        transfer = max(transfer, abs(charge(y[:n], p[:n])-Qc))
    assert transfer > .01 and err_q < 1e-11
    print(f"dt={dt:g}: Q0={Q0:.7f} max rel Q={err_q:.3e}, "
          f"max rel E={err_e:.6e}, max cell transfer={transfer:.6f}")
    return err_e, np.r_[y, p]


def bloch(t):
    # Cell translation 3a. Each positive bond is counted once.
    H = L.astype(complex)
    for j in range(3):
        for i in np.flatnonzero(X[:, j] == 1):
            target = X[i].copy()
            target[j] = -1
            r = np.flatnonzero(np.all(X == target, axis=1))[0]
            H[i, i] += 1
            H[r, r] += 1
            H[i, r] -= np.exp(3j*t[j])
            H[r, i] -= np.exp(-3j*t[j])
    return H


def dispersion(t):
    return 4*np.sum(np.sin(t/2)**2)


def lattice_test():
    assert adj.sum() == 108
    check(bloch(np.zeros(3))@F, 3*F)
    tensor = np.einsum("ai,aj,ak,al->ijkl", *([np.eye(3)]*4))
    eye = np.eye(3)
    iso = (np.einsum("ij,kl->ijkl", eye, eye) +
           np.einsum("ik,jl->ijkl", eye, eye) +
           np.einsum("il,jk->ijkl", eye, eye))/5
    check(np.trace(tensor-iso, axis1=0, axis2=1), np.zeros((3, 3)))
    for u, factor in zip(axes, (1., .5, 1/3)):
        check(np.einsum('ijkl,i,j,k,l', tensor, u, u, u, u), factor)
        errors = []
        for r in (.2, .1):
            t = r*u
            v = np.exp(1j*X@t)
            x = dispersion(t)
            check(bloch(t)@v, x*v)
            check(np.linalg.eigvalsh(bloch(t))[0], x)
            errors.append(abs(x-r*r+factor*r**4/12))
        assert 63 < errors[0]/errors[1] < 65
        print(f"quartic factor {factor:.8f}, sixth-order ratio {errors[0]/errors[1]:.5f}")


def rotating(s, b):
    # q0=0 and g=0; G may be nonzero. Omega is the background frequency.
    G = coupling(0., b)
    check(G.T@np.ones(n), 0)
    om2 = (s-1)*(3*s-1)
    M = 4*s*(3*s-2)
    d = 3-om2
    assert s >= 1 and d > b*b
    Z = 1+4*om2/M
    speed2 = (1-(2/3)*b*b/(d-b*b/3))/Z
    dim = n+4
    eye = np.eye(dim)
    J = np.block([[np.zeros_like(eye), -eye], [eye, np.zeros_like(eye)]])
    zeros = np.zeros((dim, dim))
    def band(t):
        phase = np.block([[bloch(t), G], [G.T, d*np.eye(4)]])
        radial = phase + np.diag(np.r_[M*np.ones(n), np.zeros(4)])
        stiffness = np.block([[radial, zeros], [zeros, phase]])
        # First-order time evolution of both real components at Bloch t.
        generator = np.block([[np.zeros_like(stiffness), np.eye(2*dim)],
                              [-stiffness, -2*np.sqrt(om2)*J]])
        spectrum = np.linalg.eigvals(generator)
        assert np.max(abs(spectrum.real)) < 1e-8
        return np.min(abs(spectrum))**2

    def quartic(u):
        # Taylor coefficients of the co-rotating Bloch pencil at omega=r*sqrt(speed2).
        P = np.zeros((2*dim, 2*dim))
        P[:n, :n] = bloch(np.zeros(3)).real
        P[n:dim, n:dim] = d*np.eye(4)
        P[:n, n:dim], P[n:dim, :n] = G, G.T
        P[dim:, dim:] = P[:dim, :dim]
        P[:n, :n] += M*I
        e0 = np.r_[np.zeros(dim), np.ones(n)/np.sqrt(n), np.zeros(4)]
        check(P@e0, 0)
        Pinv = np.linalg.inv(P+np.outer(e0, e0)) - np.outer(e0, e0)
        coeff = [P]
        for j, factorial in enumerate((1, 2, 6, 24), 1):
            C = np.zeros_like(P, dtype=complex)
            for axis in range(3):
                face = np.flatnonzero(X[:, axis] == 1)
                opposite = np.flatnonzero(X[:, axis] == -1)
                z = -(3j*u[axis])**j/factorial
                for off in (0, dim):
                    C[off+face, off+opposite] = z
                    C[off+opposite, off+face] = np.conj(z)
            if j == 1:
                C -= 2j*np.sqrt(om2*speed2)*J
            if j == 2:
                C -= speed2*np.eye(2*dim)
            check(C, C.conj().T)
            coeff.append(C)
        v = [e0]
        for j in range(1, 5):
            rhs = sum(coeff[m]@v[j-m] for m in range(1, j+1))
            if j < 4:
                check(e0@rhs, 0)
                v.append(-Pinv@rhs)
        check((e0@rhs).imag, 0)
        return (e0@rhs).real/Z

    fourth = np.array([quartic(u) for u in axes])
    B4 = 1.5*(fourth[0]-fourth[2])
    A4 = fourth[0]-B4
    check(fourth[1], A4+B4/2)
    if b == 0:
        check(A4, (1-1/Z)**2/(M+4*om2))
        check(B4, -1/(12*Z))
    for u, f4 in zip(axes, fourth):
        estimates = []
        for r in (.04, .02):
            x = dispersion(r*u)
            y = band(r*u)
            estimates.append(y/r**2)
            assert abs(y-speed2*r*r-f4*r**4) < 0.1*r**6
            if b == 0:
                D = M+4*om2
                exact = 2*x*(x+M)/(2*x+D+np.sqrt(D**2+16*om2*x))
                check(y, exact)
                series = x/Z + (1-1/Z)**2*x*x/D
                assert abs(y-series) < x**3
        check((4*estimates[1]-estimates[0])/3, speed2, 1e-7)
    print(f"s={s:g}, b={b:g}: c_eff^2={speed2:.10f} A4={A4:.10f} B4={B4:.10f}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    runs = [verlet(dt) for dt in (.02, .01, .005)]
    for coarse, fine in zip(runs, runs[1:]):
        assert 3.9 < coarse[0]/fine[0] < 4.1
    order_ratio = np.linalg.norm(runs[0][1]-runs[1][1])/np.linalg.norm(runs[1][1]-runs[2][1])
    assert 3.9 < order_ratio < 4.1
    print(f"Verlet trajectory difference ratio {order_ratio:.6f}")
    lattice_test()
    rotating(1., 0.)
    rotating(1.25, 0.)
    rotating(1.25, .2)
    print("PASS: U(1), Bloch expansion and effective phase metric")
