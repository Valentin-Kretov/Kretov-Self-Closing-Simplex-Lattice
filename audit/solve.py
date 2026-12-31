from KSCSL_modes import *
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator,eigsh,cg
sig=np.sqrt(W)
def grid(m):
    n=3*m
    def cell(x):return x.reshape(m,3,m,3,m,3).transpose(0,2,4,1,3,5).reshape(-1,27)
    def site(x):return x.reshape(m,m,m,3,3,3).transpose(0,3,1,4,2,5).reshape(-1)
    def lap(x):
        z=x.reshape(n,n,n)
        return (6*z-sum(np.roll(z,i,j) for i in [-1,1] for j in range(3))).ravel()
    return cell,site,lap
def solve(m,Q,center=0,stability=False):
    cell,site,lap=grid(m)
    n=3*m
    R=(3*Q/(4*np.pi*sig))**(1/3)
    r=np.sqrt(sum((i-n//2-center)**2 for i in np.indices((n,)*3))).ravel()
    a=1/np.sqrt(1+np.exp(2*(r-R)))
    def unpack(x):return x[:n**3],x[n**3:].reshape(-1,3)
    def pack(a,b):return np.r_[a,b.ravel()]
    def fun(x):
        a,b=unpack(x)
        s=a*a
        norm=x@x
        w=Q/norm
        l=lap(a)
        h=cell(a)@U
        val=.5*(Q*w+a@l+s@((s-1)**2)+np.sum(3*b*b+2*b*h))
        return val,pack(l+(f(s)-w*w)*a+site(b@U.T),(3-w*w)*b+h)
    x=pack(a,-cell(a)@U/3)
    t=minimize(fun,x,jac=True,method='L-BFGS-B',options=dict(ftol=1e-15,gtol=1e-11,maxiter=300))
    x=t.x
    def hess(x,p,phase=False):
        a,b=unpack(x)
        u,v=unpack(p)
        w=Q/(x@x)
        s=a*a
        L=pack(lap(u)+(f(s)-w*w)*u+site(v@U.T),(3-w*w)*v+cell(u)@U)
        if not phase:L+=pack(2*s*(6*s-4)*u,0*v)+4*w*w*x*(x@p)/(x@x)
        return L
    for _ in range(2):
        grad=fun(x)[1]
        if max(abs(grad))<1e-11:break
        delta,info=cg(LinearOperator((len(x),)*2,matvec=lambda p:hess(x,p)),grad,rtol=1e-7,maxiter=300)
        if info: break
        x-=delta
    a,b=unpack(x)
    w=Q/(x@x)
    e,g=fun(x)
    print(m,Q,center,'omega,E/Q,peak,err,tail,core',w,e/Q,a.max(),np.max(abs(g)),np.max(abs(a.reshape(n,n,n)[0])),np.sum(a[r<4.5]**2)/(x@x),flush=True)
    if stability:
        for ph in [False,True]:
            mat=LinearOperator((len(x),)*2,matvec=lambda p:hess(x,p,ph))
            print('phase' if ph else 'radial',eigsh(mat,k=3,which='SA',tol=1e-8,return_eigenvectors=False),flush=True)
    return a,b,w,e
if __name__=='__main__':
    for Q in (27*sig,125*sig,343*sig,729*sig,1000*sig):
        solve(7,Q,stability=True)
