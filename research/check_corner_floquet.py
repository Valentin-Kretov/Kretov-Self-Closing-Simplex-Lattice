"""Optional NumPy test of all 54 phase-space directions, without K5."""
from math import sqrt
import numpy as np
from verify_corner import U,D,N,quadrature,maximum,require

L = np.eye(27)
for i,row in enumerate(N):
    L[i,i] += len(row)
    L[i,row] = -1
u,d = np.array(U,float),np.array(D,float)
form = np.eye(54)[np.r_[27:54,0:27]]
form[27:] *= -1


def rhs(y):
    x = y[:27]
    m = y[54:].reshape(54,54)
    return np.concatenate((y[27:54],-L@x+4*x**3-3*x**5,m[27:].ravel(),
        (-L@m[:27]+(12*x*x-15*x**4)[:,None]*m[:27]).ravel()))


def run(a,mode,n):
    t = quadrature(a)[0]
    dt = t/n
    x = a*u
    v = np.zeros(27)
    if mode == "contrast":
        x = a*d
    elif mode == "sync":
        x += a*d
    elif mode == "quarter":
        v = sqrt(4*a*a-2*a**4+a**6)*d
    elif mode != "corner":
        raise ValueError(mode)
    initial = np.r_[x,v,np.eye(54).ravel()]
    y = initial.copy()
    for _ in range(n):
        k = rhs(y)
        l = rhs(y+dt*k/2)
        m = rhs(y+dt*l/2)
        r = rhs(y+dt*m)
        y += (dt/6)*(k+2*l+2*m+r)
    mat = y[54:].reshape(54,54)
    closure = np.max(np.abs(y[:54]-initial[:54]))
    defect = np.max(np.abs(mat.T@form@mat-form))
    require(closure<1e-7 and defect<1e-7, (closure,defect))
    rho = max(abs(np.linalg.eigvals(mat)))
    # Tangent action on the two oscillator planes. Both must return at T'=0.
    err = 0.
    for direction in (u,d):
        for vec in (np.r_[direction,0*direction],np.r_[0*direction,direction]):
            err = max(err,np.max(abs(mat@vec-vec)))
    return rho,err,closure,defect


def main():
    peak = maximum()
    print("amplitude mode radius tangent_error closure symplectic_error")
    for a in (0.75,peak,1.):
        for mode in ("corner","contrast","sync","quarter"):
            row = run(a,mode,1536)
            coarse = run(a,mode,768)
            require(abs(row[0]-coarse[0])<2e-5, "refinement")
            if a == peak:
                require(abs(row[0]-1)<2e-6, "spectral control")
                if mode in ("sync","quarter"):
                    require(row[1]<1e-8, "stationary tangent")
            if a == 1:
                require(row[0]>1.4, "unstable unit orbit")
            print(f"{a:.10f} {mode:9} {row[0]:.10f}",*(f"{x:.2e}" for x in row[1:]))


if __name__ == "__main__":
    main()
