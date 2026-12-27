"""K-SCSL 30. Independent Poisson brackets on a periodic cubic complex."""
from itertools import combinations
import numpy as np

def shift(x,i):
    return np.roll(x,-1,axis=i)

def mean(x,i):
    return (x+shift(x,i))/2

def diff(x,i,a):
    return (shift(x,i)-x)/a

def adj(x,i,a):
    return (np.roll(x,1,axis=i)-x)/a

def wedge(n,m,i,a):
    return (n*shift(m,i)-m*shift(n,i))/a

def check(x,y):
    np.testing.assert_allclose(x,y,atol=2e-11,rtol=2e-11)

def brackets(n,m,q,p,A,E,a,compact=False):
    """Unit kinetic/gradient constants. Return volume averages."""
    axes=range(3)
    def gradients(r):
        dq=r*q*(q*q-1)*(3*q*q-1)
        dp=r*p
        da=np.zeros_like(A)
        de=np.empty_like(E)
        for i in axes:
            dq+=adj(mean(r,i)*diff(q,i,a),i,a)
            de[i]=mean(r,i)*E[i]
        for i,j in combinations(axes,2):
            f=diff(A[j],i,a)-diff(A[i],j,a)
            h=mean(mean(r,i),j)*(np.sin(f) if compact else f)
            da[j]+=adj(h,i,a)
            da[i]-=adj(h,j,a)
        check(sum(adj(da[i],i,a) for i in axes),0)
        return dq,dp,da,de
    x,y,u,v=gradients(n)
    X,Y,U,V=gradients(m)
    direct=np.array([(x*Y-y*X).mean(),(u*V-v*U).sum(axis=0).mean()])
    scalar=sum((wedge(n,m,i,a)*mean(p,i)*diff(q,i,a)).mean() for i in axes)
    gauge=0.
    for i,j in combinations(axes,2):
        f=diff(A[j],i,a)-diff(A[i],j,a)
        flux=np.sin(f) if compact else f
        gauge+=(flux*(wedge(mean(n,j),mean(m,j),i,a)*mean(E[j],i)
                      -wedge(mean(n,i),mean(m,i),j,a)*mean(E[i],j))).mean()
    check(direct,[scalar,gauge])
    return direct

def run():
    rng=np.random.default_rng(3027)
    for k in (3,5):
        for compact in (False,True):
            for _ in range(25):
                n,m,q,p,chi=rng.normal(size=(5,k,k,k))
                A,E=rng.normal(size=(2,3,k,k,k))
                a=1.
                y=brackets(n,m,q,p,A,E,a,compact)
                B=A+np.array([diff(chi,i,a) for i in range(3)])
                check(y,-brackets(m,n,q,p,B,E,a,compact))
    print("100 random cases: brackets, gauge invariance, divergence, antisymmetry PASS")
    print("n   scalar       transverse   absolute error   error ratio")
    prev=None
    for k in (3,9,27,81):
        a=2*np.pi/k
        q=np.broadcast_to(np.sin(a*np.arange(k))[:,None,None],(k,k,k))
        one=np.ones_like(q)
        A=np.zeros((3,)+q.shape)
        E=np.zeros_like(A)
        A[1]=q
        E[1]=one
        val=brackets(one,q,q,one,A,E,a)
        exact=.5*np.sinc(1/k)**2
        check(val,[exact,exact])
        error=abs(val[0]-.5)
        print(f"{k:2}  {val[0]:.9f}  {val[1]:.9f}  {error:.9f}      {prev/error if prev else 0:.4f}")
        if prev is not None and not 7.7<prev/error<9.1:
            raise ArithmeticError("convergence")
        prev=error
    # Mask varying across the measured edge; the bracket need not agree at finite a.
    for k in (3,9,27,81):
        a=2*np.pi/k
        f=np.sin(a*np.arange(k))
        q=np.broadcast_to(f[:,None,None]*f[None,:,None],(k,k,k))
        one=np.ones_like(q)
        A=np.zeros((3,)+q.shape)
        E=np.zeros_like(A)
        A[1]=q
        E[1]=one
        val=brackets(one,q,q,one,A,E,a)
        s=.25*np.sinc(1/k)**2
        check(val,[2*s,s*np.cos(np.pi/k)**2])
        print(f"oblique n={k}: gauge / (scalar/2) = {2*val[1]/val[0]:.9f}")
    # Exhaust all nonzero Fourier modes on two tori.
    for k in (3,9):
        d=(np.exp(2j*np.pi*np.indices((k,k,k)).reshape(3,-1).T[1:]/k)-1)
        c=np.zeros((len(d),3,3),complex)
        for row,(i,j) in enumerate(combinations(range(3),2)):
            c[:,row,j]=d[:,i]
            c[:,row,i]=-d[:,j]
        lam=(abs(d)**2).sum(axis=1)
        check(np.linalg.eigvalsh(c.conj().transpose(0,2,1)@c),
              np.column_stack((0*lam,lam,lam)))
        print(k**3-1,"nonzero modes, one gauge direction, two transverse modes PASS")
    for _ in range(100):
        r=np.exp(rng.uniform(-1,1,3))
        const=np.exp(rng.uniform(-1,1))
        e=const/r
        b=np.array([r[i]*r[j]/const for i,j in combinations(range(3),2)])
        weighted=np.sqrt(b)[None,:,None]*c*np.sqrt(e)[None,None,:]
        target=(abs(d)**2) @ r
        check(np.linalg.eigvalsh(weighted.conj().transpose(0,2,1)@weighted),
              np.column_stack((0*target,target,target)))
    # An isolated change in the xy stiffness splits the two y,z modes for k along x.
    ix=np.flatnonzero((abs(d[:,0])>0)&(abs(d[:,1])==0)&(abs(d[:,2])==0))[0]
    split=np.diag([np.sqrt(1.1),1.,1.])@c[ix]
    check(np.linalg.eigvalsh(split.conj().T@split)/lam[ix],[0.,1.,1.1])
    print("100 homogeneous anisotropies x 728 modes PASS")
if __name__=="__main__":
    run()
