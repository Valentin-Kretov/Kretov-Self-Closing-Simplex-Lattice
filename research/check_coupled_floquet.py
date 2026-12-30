"""64-dimensional variational flow on the K5 orbit with Gamma27 at rest.
Optional independent check: Python 3.10+ and NumPy. No SciPy dependency.
"""
import numpy as np
from verify_simplex_orbit import period, channels, require
from verify_kscsl import X, N

L = np.eye(27)
for i, row in enumerate(N):
    L[i,i] += len(row)
    L[i,row] = -1
ports = np.array([[int(sum(map(abs,x)) == 1 and x[j] != 0) for j in range(3)]
                  for x in X])


def step(f,y,dt):
    a = f(y)
    b = f(y+dt*a/2)
    c = f(y+dt*b/2)
    d = f(y+dt*c)
    return y+dt*(a+2*b+2*c+d)/6


def test(g, n):
    t = period(1.)
    dt = t/n
    require(n%6 == 0, "phase grid")
    pair = np.array([1.,0.])
    def osc(p):
        x,v = p
        return np.array([v,-6*x+4*x**3-3*x**5])
    for _ in range(n//6):
        pair = step(osc,pair,dt)
    b,p = pair
    start = np.array([1.,b,-b,-1.,0.,0.,p,-p,0.,0.])
    y = np.concatenate((start,np.eye(64).ravel()))
    def rhs(y):
        x = y[:5]
        q = channels(x)
        mat = y[10:].reshape(64,64)
        u,v = mat[:5],mat[5:32]
        h = 6-12*x*x+15*x**4
        # The mixed Hessian of sum_i g Q_i psi_i^2 / 2 vanishes at psi=0.
        return np.concatenate((y[5:10],x.sum()-6*x+4*x**3-3*x**5,
            mat[32:].ravel(),(u.sum(axis=0)-h[:,None]*u).ravel(),
            (-L@v-g*(ports@q)[:,None]*v).ravel()))
    for _ in range(n):
        y = step(rhs,y,dt)
    require(np.max(np.abs(y[:10]-start))<1e-8, "orbit closure")
    m = y[10:].reshape(64,64)
    form = np.eye(64)[np.r_[32:64,0:32]]
    form[32:] *= -1
    defect = np.max(np.abs(m.T@form@m-form))
    require(defect < 2e-7, "symplectic defect")
    k = np.r_[0:5,32:37]
    cell = np.r_[5:32,37:64]
    a = m[np.ix_(k,k)]
    c = m[np.ix_(cell,cell)]
    singular = np.linalg.svd(a-np.eye(10),compute_uv=False)
    require(sum(singular<1e-6) == 2, "two independent phase tangents")
    require(sum(abs(np.linalg.eigvals(a)-1)<1e-3) == 4, "unit multipliers")
    return max(abs(np.linalg.eigvals(c))),defect


if __name__ == "__main__":
    for coupling in (0.,0.2,1.):
        coarse,_ = test(coupling,768)
        rho,err = test(coupling,1536)
        require(abs(rho-coarse)<1e-7, "step refinement")
        require(rho>1.1 if coupling==1 else abs(rho-1)<1e-7, "cell control")
        print(f"g={coupling:g} cell_radius={rho:.10f} symplectic_error={err:.2e}")
