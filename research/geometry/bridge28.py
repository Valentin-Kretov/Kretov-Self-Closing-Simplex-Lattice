"""K-SCSL §28. Python 3.10+ and NumPy. Dimensionless tests, no fitted constants."""
import csv
from collections import Counter
from pathlib import Path
from fractions import Fraction as Q
import numpy as np
from spectrum27 import PORTS, E, J, X, matrix, top, require

HERE = Path(__file__).parent


def close(x, y, tol=2e-11):
    np.testing.assert_allclose(x, y, rtol=tol, atol=tol)


def cell():
    A = matrix(PORTS)
    M, d, _ = top(A)
    require(d == 18, 'normalization')
    L = 6*E - A
    require(not (L@M - 9*M).any(), 'eigenvalue')
    require(np.array_equal(M@M, d*M), 'projector')
    require(np.all(M.diagonal() == 4), 'local weights')
    require(np.array_equal(M % 3, np.linalg.matrix_power(A, 4) % 3), 'finite field')
    # Conditional site probabilities M_ij^2 / (18 M_ii) are exact.
    for row in M:
        require(Counter(row**2) == {16:1, 4:10, 1:16}, 'shells')
        require(sum(int(w)**2 for w in row) == 72, 'probability')
    P = M/d
    H = E - J/27  # mean-zero space
    close(P@H, P)
    close(P[0,0]/H[0,0], 3/13)

    close(np.trace(P), 6)
    ev, U = np.linalg.eigh(L.astype(float))
    close(ev, np.repeat([0,3,6-np.sqrt(3),6,6+np.sqrt(3),9],[1,4,6,4,6,6]))
    close(U[:,-6:]@U[:,-6:].T, P)
    with (HERE/'readout.csv').open('w', newline='', encoding='utf-8') as fp:
        w=csv.writer(fp)
        w.writerow(['x','y','z','M_i0','conditional_probability'])
        for xyz,b in zip(X,M[:,0]):
            w.writerow([*xyz,b,Q(int(b)**2,72)])
    print('Delta: 27 inputs, 729 probabilities, weight 2/9, mean-zero conditional weight 3/13')
    print('Shell counts 1:10:16, total conditional probabilities 2/9,5/9,2/9')
    return ev[1:], U[:,1:], P, H


def gauss():
    # Closed, periodic axis complex. D boundary, C face loops.
    def shift(i,k):
        v=list(X[i])
        v[k]=(v[k]+1)%3
        return X.index(tuple(v))
    D = np.zeros((27,81), int)
    C = np.zeros((81,81), int)
    for i in range(27):
        for k in range(3):
            j=shift(i,k)
            D[i,3*i+k]=-1
            D[j,3*i+k]=1
            m=(k+1)%3
            col=3*i+k
            C[3*i+k,col]=1
            C[3*j+m,col]=1
            C[3*shift(i,m)+k,col]=-1
            C[3*i+m,col]=-1
    require(not (D@C).any() and not D.sum(0).any(),'boundary')
    values=np.linalg.eigvalsh(C@C.T)
    close(values,np.repeat([0,3,6,9],[29,12,24,16]))
    # Local transverse edge readout and checks independent of a choice of basis.
    spectrum, modes = np.linalg.eigh(C@C.T)
    low=modes[:,abs(spectrum-3)<1e-8]
    live=modes[:,spectrum>1e-8]
    close((low**2).sum(1)/(live**2).sum(1),3/13)
    close(D@live,0)
    print("U(1): low-band weight 12/52 = 3/13 at all 81 transverse edge inputs")
    rho=E[1]-E[2]
    field=np.linalg.lstsq(D,-rho,rcond=None)[0]
    close(rho+D@field,0)
    s=Q(5,4)
    sigma2=(s-1)*(3*s-1)
    mass=4*s*(3*s-2)
    require(mass/(mass+4*sigma2)==Q(35,46),'global phase speed')
    require(27*s>0 and sigma2>0,'nonzero charge')
    charged=np.ones(27)*float(s)*np.sqrt(float(sigma2))
    field=np.linalg.lstsq(D,-charged,rcond=None)[0]
    close(charged+D@field,charged)
    print('Gauss: neutral source PASS, uniform rotating charge excluded; transverse modes 52')
    return np.sqrt(values[29:])


def clock(ev,U,P,H):
    # Units hbar=1. C0 is the coefficient of the *assumed* FLRW action.
    # No measured value of G or cosmological input is used.
    C0=1.
    energy=np.sqrt(ev)
    K=2*np.sqrt(C0*energy)
    psi=H[:,0]/np.sqrt(H[0,0])
    coeff=U.T@psi
    close(np.sum(abs(coeff)**2),1)
    close(np.sum(abs(coeff[-6:])**2),3/13)
    expected=0.
    with (HERE/'clock.csv').open('w', newline='', encoding='utf-8') as fp:
        w=csv.writer(fp)
        w.writerow(['scale_delta','site_0_effect','top_band','norm','constraint_residual'])
        for delta in np.linspace(0,8,161):
            phase=np.exp(-1j*K*delta)
            z=coeff*phase
            state=U@z
            d2=U@(-K*K*z)
            residual=np.linalg.norm(d2+4*C0*U@(energy*z))
            expected=max(expected,residual)
            close(np.vdot(state,state),1)
            close(np.vdot(state,P@state),3/13)
            close(np.vdot(z,energy*z),np.vdot(coeff,energy*coeff))
            close(state[0],phase.sum()/np.sqrt(27*26))
            w.writerow([delta,abs(state[0])**2,np.linalg.norm(P@state)**2,
                        np.linalg.norm(state)**2,residual])
    require(expected<1e-10,'constraint')
    print('Delta probe: 161 internal-clock readings; max constraint residual %.3g'%expected)
    # Finite differences of states, independent of analytic d2.
    state_at=lambda a:U@(coeff*np.exp(-1j*K*a))
    def error(h):
        acc=(state_at(1+h)+state_at(1-h)-2*state_at(1))/h**2
        return np.linalg.norm(acc+4*C0*U@(energy*(U.T@state_at(1))))
    ratio=error(.01)/error(.005)
    require(3.98<ratio<4.02,'convergence')
    print('finite-difference constraint residual ratio %.7f'%ratio)
    # A two-mode state gives an independent relative-phase observable.
    j,k=0,len(K)-1
    for a in np.linspace(0,8,101):
        z=np.exp(-1j*K[[j,k]]*a)/np.sqrt(2)
        close(abs(z.sum()/np.sqrt(2))**2,np.cos((K[k]-K[j])*a/2)**2)
    ratio=(9**.25-3**.25)/(6**.25-3**.25)
    for constant in (.01,1.,100.):
        freq=2*np.sqrt(constant)*np.array([3.,6.,9.])**.25
        close((freq[2]-freq[0])/(freq[1]-freq[0]),ratio)
    print("relative two-mode periods (3,6)/(3,9): %.12f"%ratio)
    print('two-mode fringe period in scale coordinate %.10f'%(2*np.pi/(K[k]-K[j])))


def radiation(omega):
    # A homogeneous test in the reduced gauge sector, all modes occupied equally.
    kappa=1.
    V0=27.
    C0=3*V0/kappa
    E0=omega.sum()
    slope=np.sqrt(E0/C0)
    for eta in np.linspace(0.,2.,101):
        a=1+slope*eta
        t=eta+.5*slope*eta**2
        close(a*a,1+2*slope*t)
        da=slope/a
        H=da/a
        rho=E0/(V0*a**4)
        pressure=rho/3
        close(3*H*H,kappa*rho)
        close(-2*H*H,-kappa*(rho+pressure)/2)
        close(-4*H*rho+3*H*(rho+pressure),0)
        close(-(2*C0*a*da)**2/(4*C0)+E0,0)
        close(np.exp(-1j*2*np.sqrt(C0*E0)*(a-1)),
              np.exp(-2j*E0*eta))
    print('FLRW input: radiation scaling, continuity, both Friedmann equations, 101 samples')


if __name__=='__main__':
    data=cell()
    photons=gauss()
    clock(*data)
    radiation(photons)
    print('PASS')
