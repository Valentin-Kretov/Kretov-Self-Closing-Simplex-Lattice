"""Periodic pair of opposite vortex rings. Fixed initial state in both controls."""
import numpy as np
from verify_phase_signal import U, W, D, C, f, blocks


def disk(n, radius):
    x = np.arange(n)-n//2
    h = np.zeros((n,)*3)
    h[:,:,n//2] = x[:,None]**2+x[None,:]**2 < radius**2
    w = 2-2*np.cos(2*np.pi*np.fft.fftfreq(n))
    den = w[:,None,None]+w[None,:,None]+w[None,None,:]
    den[0,0,0] = 1
    source = 2*np.pi*(np.roll(h,1,2)-h)
    return np.fft.ifftn(np.fft.fftn(source)/den).real


def count(z):
    a = [np.angle(np.roll(z,-1,j)*z.conj()) for j in range(3)]
    assert np.min(abs(z))>0 and max(np.max(abs(h)) for h in a)<np.pi
    v = []
    for j in range(3):
        b,c = (j+1)%3,(j+2)%3
        curl = a[b]+np.roll(a[c],-1,b)-np.roll(a[b],-1,c)-a[c]
        v.append(np.rint(curl/(2*np.pi)).astype(int))
        assert not v[-1].sum(axis=(b,c)).any()
    assert not np.any(sum(np.roll(h,-1,k)-h for k,h in enumerate(v)))
    return np.abs(v).sum()


def cells(z):
    m = len(z)//3
    return z.reshape(m,3,m,3,m,3).transpose(0,2,4,1,3,5).reshape(-1,27)


def run(dt, coupled):
    m = 12
    a = disk(3*m,4)
    y = blocks(U,W)[0][:27]
    z = np.tile(y.reshape(3,3,3),(m,)*3)*np.exp(1j*(np.roll(a,-6,2)-np.roll(a,6,2)))
    q = -cells(z)@U/D
    v, p = 1j*np.sqrt(W)*z, 1j*np.sqrt(W)*q
    u = U.copy()
    if not coupled:
        u[C] = 0

    def lap():
        return 6*z-sum(np.roll(z,i,j) for i in [-1,1] for j in range(3))

    def force():
        h = (q@u.T).reshape(m,m,m,3,3,3).transpose(0,3,1,4,2,5).reshape(z.shape)
        return -lap()-f(abs(z)**2)*z-h, -3*q-cells(z)@u

    def energy():
        e = np.sum(abs(v)**2+abs(z)**2*(abs(z)**2-1)**2+(z.conj()*lap()).real)
        e += np.sum(abs(p)**2+3*abs(q)**2+2*(q.conj()*(cells(z)@u)).real)
        return e/2, (np.vdot(z,v)+np.vdot(q,p)).imag

    E,Q = energy()
    l,h = force()
    counts = [count(z)]
    errors = []
    for i in range(1,round(18/dt)+1):
        v += dt*l/2
        p += dt*h/2
        z += dt*v
        q += dt*p
        l,h = force()
        v += dt*l/2
        p += dt*h/2
        if i%round(.5/dt)==0:
            e,o = energy()
            counts.append(count(z))
            errors.append((abs(e/E-1),abs(o/Q-1)))
    err = np.max(errors,axis=0)
    print(dt, coupled, counts[0], "last nonzero sample", max(i/2 for i,x in enumerate(counts) if x), err)
    assert counts[0]==56 and not any(counts[24:])
    assert err[0]<1e-4 and err[1]<1e-10


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    for step in [.02,.01]:
        for active in [True,False]:
            run(step,active)
