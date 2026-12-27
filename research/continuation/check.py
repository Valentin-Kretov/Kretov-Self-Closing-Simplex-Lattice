"""K-SCSL. Independent checks of reduced dynamics, path averages and inversion."""
from itertools import product, permutations, combinations
import numpy as np
from math import cos, sin, sqrt
from fractions import Fraction

X=np.array(list(product(range(-1,2),repeat=3)))
D=X[14:]
h=(D*D).sum(1)
I=np.eye(3,dtype=int)
same=np.testing.assert_array_equal
near=np.testing.assert_allclose


def paths():
    edges={(i,j):k for k,(i,j) in enumerate((i,j) for i,j in
           combinations(range(27),2) if abs(X[i]-X[j]).sum()==1)}
    P=np.zeros((27,54),int)
    index={tuple(x):i for i,x in enumerate(X)}
    for row,x in enumerate(X):
        routes=list(permutations(np.flatnonzero(x)))
        for route in routes:
            start=13
            pos=np.zeros(3,int)
            for axis in route:
                pos[axis]=x[axis]
                end=index[tuple(pos)]
                P[row,edges[tuple(sorted((start,end)))]]+=int(np.sign(end-start))*6//len(routes)
                start=end
    C=X.T@P
    same(C@C.T,1848*I)
    print("path norm squared",Fraction(1848,36*18))


def probes(kind,n):
    angle=.2
    speed=sqrt(4*(1-cos(angle))+1-cos(2*angle))
    q=np.array([1.,1.,angle if kind=='A' else 0.,1.,1.])
    p=np.array([0.,0.,speed if kind=='E' else 0.,0.,0.])
    def grad(x):
        return x*(x*x-1)*(3*x*x-1)
    def acc(q):
        u,v,a,r,s=q
        return np.array([2*(v-u)-grad(u),u-v-grad(v)-2*v*(1-cos(a)),
                         -(1+v*v)*sin(a)-sin(2*a),-(3+v*v)*r,-(6+v*v)*s])
    def energy(q,p):
        u,v,a=q[:3]
        V=lambda x:x*x*(x*x-1)**2/2
        return (.5*p[0]**2+p[1]**2+p[2]**2+V(u)+2*V(v)+(u-v)**2
                +2*(1+v*v)*(1-cos(a))+1-cos(2*a))
    E=energy(q,p)
    times=[]
    for j in range(n):
        prev=q
        p+=acc(q)/(2*n)
        q=q+p/n
        p+=acc(q)/(2*n)
        for i in [3,4]:
            if prev[i]>0>=q[i]:
                times.append((j+prev[i]/(prev[i]-q[i]))/n)
    assert len(times)==2 and abs(energy(q,p)-E)<1e-7
    return times


def modes():
    U=np.exp(2j*np.pi*(X@X.T)/3)/sqrt(27)
    near(U@U,np.eye(27)[::-1],atol=2e-14)
    near(U[:,13],1/sqrt(27))
    T=(X@D.T+1)%3-1
    same(T.T@T,18*np.eye(13,dtype=int))
    same(X.T@T[:,h>1],0)
    L=6*np.eye(27,dtype=int)-(np.count_nonzero(X[:,None]-X,axis=2)==1)
    same(L@T,T*(3*h))
    for j in range(13):
        same(np.bincount(T[:,j]+1),[9,9,9])
    for lam in [6,9]:
        theta=(np.arange(4096)+.5)*np.pi/8192
        print("half-period",lam,np.pi*np.mean((lam-(np.sin(theta)*np.cos(theta))**2)**-.5))
    w=4**(3-h)
    def recover(m):
        S=D.T@((w*m)[:,None]*D)
        return (5*S-I*np.trace(S))/120
    read=lambda H: np.sum((D@H)*D,axis=1)
    for i in range(3):
        for j in range(i+1):
            H=np.outer(I[i],I[j])+np.outer(I[j],I[i])
            same(recover(read(H)),H)
    for k,l in zip(D,h):
        m=3*((D@k)%3!=0).astype(int)
        diff=120*m-read(np.rint(120*recover(m)).astype(int))
        ratio=Fraction(int(w@diff**2),int(w@m**2)*120**2)
        assert ratio==[0,Fraction(11,45),Fraction(27,70)][l-1]
    print("13 modes, 6 tensor generators and 13 residuals PASS")


if __name__=='__main__':
    paths()
    modes()
    for kind in ['vacuum','A','E']:
        times=probes(kind,8000)
        near(times,probes(kind,4000),atol=4e-8,rtol=0)
        print(kind,times,"relative lag",1-times[0]/times[1])
