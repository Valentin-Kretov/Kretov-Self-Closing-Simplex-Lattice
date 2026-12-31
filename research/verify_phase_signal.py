"""Small waves about the periodic solution of ROTATION.md. Site spacing one."""
import numpy as np
from verify_rotation import X, C, g, b, d, f, s, sigma2

W, D = float(sigma2), float(d)
U = float(b)*np.array(X)/np.sqrt(18)
U[C] = float(g)*np.array([1, 3, 9])/np.sqrt(91)
# One positive bond per site and direction. Only intercell bonds pick up a phase.
bonds = []
for i, x in enumerate(X):
    for k in range(3):
        t = list(x)
        t[k] = (x[k]+2)%3-1
        bonds.append((i, X.index(tuple(t)), k, 3 if x[k]==1 else 0))


def blocks(u, frequency):
    L = np.eye(27)*6
    for i, j, _, _ in bonds:
        L[i,j] = L[j,i] = -1
    H = L-u@u.T/(3-frequency)
    y = np.full(27, np.sqrt(float(s)))
    for _ in range(10):
        r = y*y
        h = f(r)-frequency
        y -= np.linalg.solve(H+np.diag(h+2*r*(6*r-4)), H@y+h*y)
    r = y*y
    a = np.r_[y, -u.T@y/(3-frequency)]
    P = np.block([[L+np.diag(f(r)-frequency), u],
                  [u.T, (3-frequency)*np.eye(3)]])
    R = P+np.diag(np.r_[2*r*(6*r-4), np.zeros(3)])
    assert np.linalg.norm(P@a)<1e-12 and min(y)>0
    assert np.linalg.eigvalsh(P)[1]>0 and np.linalg.eigvalsh(R)[0]>0
    return a, P, R


def response(u, frequency):
    a, P, R = blocks(u, frequency)
    B = np.zeros((30,3))
    A = np.zeros((3,3))
    for i, j, k, shift in bonds:
        B[i,k] -= shift*a[j]
        B[j,k] += shift*a[i]
        A[k,k] += shift**2*a[i]*a[j]
    assert np.linalg.norm(a@B)<1e-12
    stiffness = A-B.T@np.linalg.pinv(P)@B
    chi = a@a+4*frequency*(a@np.linalg.solve(R,a))
    return chi/27, stiffness/27


def check_wave():
    chi, K = response(U, W)
    speeds = np.sqrt(np.linalg.eigvalsh(K)/chi)
    print("chi, principal speeds", chi, speeds)
    assert 0.86668 < min(speeds) < max(speeds) < 0.86674
    z, k = response(0*U, W)
    assert np.allclose(k/z, np.eye(3)*35/46, atol=1e-12, rtol=0)
    # Independent finite-wave test via the full rotating-frame generator.
    a, P, R = blocks(U, W)
    for n in np.eye(3).tolist()+[[1,2,3]]:
        n = n/np.linalg.norm(n)
        h = 0.001
        M = np.zeros_like(P, dtype=complex)
        for i,j,k,shift in bonds:
            M[i,j] = 1-np.exp(1j*h*n[k]*shift)
            M[j,i] = M[i,j].conjugate()
        I = np.eye(30)
        O = I*0
        J = 2*np.sqrt(W)*I
        gen = np.block([[O,O,I,O], [O,O,O,I], [-R-M,O,O,J], [O,-P-M,-J,O]])
        wave = min(abs(np.linalg.eigvals(gen)))/h
        assert abs(wave-np.sqrt(n@K@n/chi)) < 1e-6
    for delta in [0.001, 0.0005]:
        vals = [response(U, W+t) for t in (-delta,delta)]
        print("central difference of mean speed vs sigma squared",
              np.diff([np.sqrt(np.linalg.eigvalsh(k)/z).mean() for z,k in vals])/(2*delta))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    check_wave()
