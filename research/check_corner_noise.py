"""Finite perturbations of the two-mode orbit. Optional, requires NumPy."""
import numpy as np
from check_corner_floquet import maximum,quadrature,u,d,L,require


def run(n,cycles=100):
    peak = maximum()
    rng = np.random.default_rng(27)
    delta = rng.normal(size=(54,8))
    delta /= np.linalg.norm(delta,axis=0)
    # First column is an unperturbed reference integrated with the same scheme.
    offsets = np.column_stack((np.zeros(54),1e-6*delta,1e-3*delta))
    amplitudes = np.array([peak,peak,1.,1.])[:,None,None]
    q = np.array([0,1,0,1])[:,None,None]
    x = amplitudes*(u[:,None]+(1-q)*d[:,None])+offsets[:27]
    v = q*np.sqrt(4*amplitudes**2-2*amplitudes**4+amplitudes**6)*d[:,None]+offsets[27:]
    dt = np.array([quadrature(a)[0]/n for a in amplitudes[:,0,0]])[:,None,None]
    def force(x):
        return -(L@x)+x*x*x*(4-3*x*x)
    def energy(x,v):
        return (np.sum(v*v+x*(L@x)+x**4*(x*x-2),axis=1))/2
    e0 = energy(x,v)
    errors = []
    drift = 0.
    for _ in range(cycles):
        for _ in range(n):
            a = force(x)
            b = force(x+dt*v/2)
            c = force(x+dt*(v+dt*a/2)/2)
            f = force(x+dt*(v+dt*b/2))
            x = x+dt*(v+dt*(a+b+c)/6)
            v = v+dt*(a+2*b+2*c+f)/6
        drift = max(drift,np.max(abs(energy(x,v)/e0-1)))
        dist = np.sqrt(np.sum((x-x[:,:,:1])**2+(v-v[:,:,:1])**2,axis=1))
        errors.append(dist[:,1:].reshape(4,2,8))
    return np.max(errors,axis=(0,3)),drift


if __name__ == "__main__":
    for n in (256,512):
        peak,err = run(n)
        print("steps/period",n,"max sampled relative energy drift",err)
        print("max stroboscopic distance for perturbations 1e-6,1e-3")
        print(peak)
        require(err<1e-4 and np.isfinite(peak).all(),"integration check")
