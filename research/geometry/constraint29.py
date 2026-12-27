"""K-SCSL 29. Algebra, lattice identities and continuum controls. Run with NumPy."""
from collections import Counter
import csv
from fractions import Fraction
from itertools import combinations
from math import lcm
from pathlib import Path
import numpy as np
from spectrum27 import X, PORTS, matrix, E, J, require

HERE = Path(__file__).parent
rng = np.random.default_rng(2901)


def close(x,y,tol=3e-10):
    np.testing.assert_allclose(x,y,rtol=tol,atol=tol)


def planes():
    axes=np.array([v for v in X if any(v)],int)
    axes=(axes+1)%3-1
    axes=axes[[next(k for k in v if k)>0 for v in axes]]
    normals=np.array([np.cross(u,v) for u,v in combinations(axes,2)])
    require(len(normals)==78,"direction pairs")
    close(axes.T@axes,9*np.eye(3),0)
    close(normals.T@normals,81*np.eye(3),0)
    for _ in range(100):
        a=rng.normal(size=(3,3))
        k=a+a.T
        b=axes@k@axes.T
        area=sum(b[i,i]*b[j,j]-b[i,j]**2 for i,j in combinations(range(13),2))
        close(-2*area/81,np.trace(k@k)-np.trace(k)**2)
        m=rng.normal(size=(3,3))
        curv=m+m.T
        close(2*np.sum((normals@curv)*normals)/81,2*np.trace(curv))
        # Metric-orthonormalized frame versus raw coordinate components.
        h=m.T@m+np.eye(3)
        w,v=np.linalg.eigh(h)
        whitened=axes@((v/np.sqrt(w))@v.T)
        close(whitened.T@whitened,9*np.linalg.inv(h))
        b=whitened@k@whitened.T
        area=sum(b[i,i]*b[j,j]-b[i,j]**2 for i,j in combinations(range(13),2))
        mixed=np.linalg.solve(h,k)
        close(-2*area/81,np.trace(mixed@mixed)-np.trace(mixed)**2)
    print("13 axes, 78 pairs, frame constants 9 and 81; 100 tensor checks PASS")


def green(L,o,label):
    # Floating inverse proposes rational coordinates. The integer residual certifies them.
    proposed=np.linalg.solve(L+J/27,E[o]-1/27)
    q=[Fraction(float(x)).limit_denominator(10**6) for x in proposed]
    den=lcm(27,*(f.denominator for f in q))
    num=np.array([int(f*den) for f in q],dtype=object)
    require(sum(num)==0 and np.array_equal(L.astype(object)@num,
            (27*E[o].astype(object)-1)*(den//27)),"exact zero-mode subtraction")
    require(np.linalg.matrix_rank(L)==26,"connected")
    print(label,"Green shells",dict(Counter(map(str,q))))
    return q


def responses(A):
    delta=green(6*E-A,0,"Delta")
    Y=np.array(X)
    a=(abs(Y[:,None]-Y).sum(2)==1).astype(int)
    opened=green(np.diag(a.sum(1))-a,13,"open")
    p=[X.index(i) for i in PORTS]
    dist=abs(Y[:,None]-Y)
    torus=(np.minimum(dist,3-dist).sum(2)==1).astype(int)
    require(torus.sum()==162,"torus edge count")
    tor=green(6*E-torus,0,"torus")
    require(all(tor[0]-tor[i]==Fraction(13,81) for i in p),"untwisted control")
    wrap=torus-a
    W=np.diag(wrap.sum(1))-wrap
    require(all(tor[i]==opened[X.index(tuple((v+1)%3 for v in x))] for i,x in enumerate(X)),"centre correspondence")
    src=E[13].copy()
    for power in range(4):
        require(not np.any(W@src),"invisible wrapping")
        src=(np.diag(a.sum(1))-a)@src
    require(np.any(W@E[4]),"port sees wrapping")
    print("open vs torus: identical central kernel, distinct port operator PASS")
    ratios=[delta[0]-delta[i] for i in p]
    require(ratios[0]/ratios[1]==Fraction(47,48) and ratios[1]==ratios[2],"drop ratio")
    require(len(set(opened[i] for i in np.flatnonzero(a[13])))==1,"isotropic control")
    print("Delta centre-to-port drops Z:X:Y",*ratios,"relative 47:48:48")
    with (HERE/'response.csv').open('w',newline='',encoding='utf-8') as fp:
        w=csv.writer(fp)
        w.writerow(['graph','x','y','z','zero_mean_response','centre_minus_site'])
        for label,coords,q,o in [('Delta',((Y+1)%3-1),delta,0),('open',Y-1,opened,13)]:
            for v,b in zip(coords,q):
                w.writerow([label,*v,b,q[o]-b])


def qutrit():
    # Directed edge operator on an exact three-site local support.
    i=np.eye(3,dtype=int)
    u=2*i-np.roll(i,1,axis=0)-np.roll(i,-1,axis=0)
    K=[np.kron(np.kron(u if j==0 else i,u if j==1 else i),u if j==2 else i)
       for j in range(3)]
    def com(x,y):
        return x@y-y@x
    n,m=[2,-1,1],[1,1,-1]
    for edges in [[(0,1)],[(0,1),(1,2)],[(0,1),(1,2),(2,0)]]:
        V={(a,b):np.diag([3*int(x[a]!=x[b]) for x in X]) for a,b in edges}
        def twice(w):
            return 2*sum(w[j]*K[j] for j in range(3))+sum((w[a]+w[b])*V[a,b] for a,b in edges)
        direct=com(twice(n),twice(m))
        edge=2*sum((n[a]*m[b]-n[b]*m[a])*com(K[a]-K[b],V[a,b]) for a,b in edges)
        require(np.array_equal(direct,edge) and direct.any(),"qutrit")
    print("exact three-level commutators for one edge, path and triangle PASS")


def scalar_edges(A):
    # Classical scalar phi^6 potential and arbitrary local lapses.
    links=np.argwhere(np.triu(A))
    for _ in range(50):
        x,p,n,m=rng.normal(size=(4,27))
        def grad(N):
            dV=N*x*(x*x-1)*(3*x*x-1)
            for i,j in links:
                f=(N[i]+N[j])*(x[i]-x[j])/2
                dV[i]+=f
                dV[j]-=f
            return dV,N*p
        dx,dp=grad(n)
        ex,ep=grad(m)
        direct=dx@ep-dp@ex
        edges=sum((n[i]*m[j]-m[i]*n[j])*(x[j]-x[i])*(p[i]+p[j])/2 for i,j in links)
        close(direct,edges)
    print("Delta: 50 scalar phi^6 brackets on 81 edges PASS")


def periodic(n,theta):
    # Flat 3-metric; functions vary along one periodic axis.
    x=2*np.pi*np.arange(n)/n
    h=2*np.pi/n
    N=np.sin(x)
    M=np.sin(2*x)
    pi=np.stack([np.cos(x),np.cos(x)+.4*np.cos(3*x),.5*np.cos(x)])
    def dx(v):
        return (np.roll(v,-1)-np.roll(v,1))/(2*h)
    def dxx(v):
        return (np.roll(v,-1)-2*v+np.roll(v,1))/h**2
    tr=pi.sum(0)
    # Derivative part of -sqrt(h) R against diagonal metric variations.
    def gq(f):
        return np.stack([np.zeros(n),dxx(f),dxx(f)])
    def gp(f):
        return 2*f*(pi-theta*tr)
    direct=h*np.sum(gq(N)*gp(M)-gp(N)*gq(M))
    w=N*dx(M)-M*dx(N)
    standard=-2*h*np.sum(w*dx(pi[0]))
    extra=2*(1-2*theta)*h*np.sum(w*dx(tr))
    return direct-standard,direct-standard-extra


def continuum():
    with (HERE/'closure_test.csv').open('w',newline='',encoding='utf-8') as fp:
        w=csv.writer(fp)
        w.writerow(['points','theta','raw_minus_shift','raw_minus_shift_minus_extra'])
        for theta in [0.,.5,1.]:
            res=[]
            for n in (32,64,128,256,512):
                err,corrected=periodic(n,theta)
                res.append((err,corrected))
                w.writerow([n,theta,err,corrected])
            require(3.9<abs(res[-2][1]/res[-1][1])<4.1,"second order")
            if theta==.5:
                require(abs(res[-1][0])<.003,"closure")
            else:
                require(abs(res[-1][0])>1,"negative control")
            print("theta",theta,"raw residual 32 -> 512",res[0][0],res[-1][0],"corrected",res[-1][1])


if __name__=="__main__":
    A=matrix(PORTS)
    planes()
    qutrit()
    scalar_edges(A)
    responses(A)
    continuum()
    print("PASS")
