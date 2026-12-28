"""K-SCSL Layer 2. Reciprocal dynamics in 27+4 coordinates.
Run: python3 research/pleroma.py. NumPy only. Test values are dimensionless.
"""
import numpy as np
from numpy.linalg import norm, eigvalsh, solve
def check(a,b):
    np.testing.assert_allclose(a,b,rtol=2e-10,atol=2e-10)

S=np.vstack((np.eye(4), np.full(4,(1-np.sqrt(5))/4)))
S-=S.mean(axis=0)
w=np.array([1.,3.,9.])/np.sqrt(91)
v=np.array([1.,-1.,0.,0.])/np.sqrt(2)
h=v-np.r_[w,1.]/np.sqrt(2)
U=np.eye(4)-2*np.outer(h,h)/(h@h)
T=U[:3,:]
X=np.indices((3,3,3)).reshape(3,27).T-1.
F=X/np.sqrt(18)
c=np.eye(27)[:,13]
L=np.array([[1.,-1,0],[-1,2,-1],[0,-1,1]])
L=np.kron(L,np.eye(9))+np.kron(np.eye(3),np.kron(L,np.eye(3)))+np.kron(np.eye(9),L)
L5=5*np.eye(5)-np.ones((5,5))
# One test point, no fitting of physical parameters.
g,b,k,m2,c2,mu2=.3,.2,.4,1.,1.,1.
K=m2*np.eye(4)+k*S.T@L5@S
G=(g*np.outer(c,w)+b*F)@T
check(S.T@S,np.eye(4))
check(S.T@np.ones(5),0)
check(T@T.T,np.eye(3))
check(T@U[3],0)
check(F.T@F,np.eye(3))
check(L@F,F)
check(c@F,0)
check(K,(m2+5*k)*np.eye(4))
check(eigvalsh(G.T@G),[0,b*b,b*b,b*b+g*g])
q=S.T@np.array([3.,1.,2.,2.,2.])
check(T@q,w)
check(G@q,g*c+b*F@w)
check(G.T@c,g*T.T@w)
check(G.T@F,b*T.T)
check(len(np.unique(np.round((G@q)[np.arange(27)!=13],12))),26)
assert norm(G@q)>0 and norm(S@G.T@c)>0
check(np.ones(5)@S@G.T,0)
H=c2*L+mu2*np.eye(27)
M=np.block([[H,G],[G.T,K]])
check(M,M.T)
assert eigvalsh(M)[0]>0
for z in [0.,.125]:
    R=solve(H-z*np.eye(27),G)
    D=K-z*np.eye(4)-G.T@R
    a=mu2-z
    rc=sum(n/(a+c2*l) for l,n in zip([0,3,6,9],[1,6,12,8]))/27
    expected=K-z*np.eye(4)-T.T@(g*g*rc*np.outer(w,w)+b*b*np.eye(3)/(a+c2))@T
    check(D,expected)
    check(solve(M-z*np.eye(31),np.eye(31))[27:,27:],solve(D,np.eye(4)))
def force(y):
    x,q=y[:27],y[27:]
    return -np.r_[c2*L@x+mu2*x*(x*x-1)*(3*x*x-1)+G@q,K@q+G.T@x]
def energy(y,p):
    x,q=y[:27],y[27:]
    return .5*(p@p+c2*x@L@x+mu2*norm(x*(x*x-1))**2+q@K@q)+x@G@q
def experiment(dt):
    y=np.r_[np.zeros(27),.1*q]
    p=np.zeros_like(y)
    E0=energy(y,p)
    drift=0.
    for _ in range(round(4/dt)):
        p+=.5*dt*force(y)
        y+=dt*p
        p+=.5*dt*force(y)
        drift=max(drift,abs(energy(y,p)-E0)/E0)
    return drift
errors=[experiment(dt) for dt in [.01,.005]]
assert 3.8<errors[0]/errors[1]<4.2
print('G rank',np.linalg.matrix_rank(G),'H min',eigvalsh(M)[0])
print('max relative energy errors',errors)
print('K-SCSL reciprocal dynamics PASS')

# §51. Orthogonal change of four-channel basis, preserving the original G and T.
# The shared scalar and the central address are distinct coordinates.
signs=((1,1,-1,-1),(1,-1,1,-1),(1,-1,-1,1))
W4=np.array(((1,1,1,1),*signs),dtype=float)/2
frame=np.vstack((U[3],T))
O=W4.T@frame
check(O.T@O,np.eye(4))
check(W4[1:]@O,T)
check(O@U[3],np.ones(4)/2)
check(G@O.T,(g*np.outer(c,w)+b*F)@W4[1:])
check(G@O.T@np.ones(4),np.zeros(27))
check(O@K@O.T,K)
W27=np.column_stack((np.ones(27)/np.sqrt(27),F))
lift=W27@W4
check(lift.T@lift,np.eye(4))
check(F.T@lift,W4[1:])
check(lift@np.ones(4)/2,np.ones(27)/np.sqrt(27))
check(L@lift[:,0],F@W4[1:,0])
print('Axis PASS | basis transport, unchanged G, K4 and 4 -> 27 -> 4 recovery')

# One explicit family carrying all four amplitudes through higher channel counts.
# Interior frames are a choice. Only their uniform columns are canonical.
frames={4:W4.T,27:W27}
for n in range(5,27):
    Vn=np.zeros((n,4))
    Vn[:,0]=1/np.sqrt(n)
    for r in range(1,4):
        Vn[:r,r]=1
        Vn[r,r]=-r
        Vn[:,r]/=np.sqrt(r*(r+1))
    frames[n]=Vn
route=sorted(frames)
arrival=np.eye(4)
for a,d in zip(route,route[1:]):
    Jstep=frames[d]@frames[a].T
    check(frames[d].T@frames[d],np.eye(4))
    check(Jstep@frames[a],frames[d])
    arrival=Jstep@arrival
check(arrival,lift)
check(arrival.T@arrival,np.eye(4))
check(arrival[13],W4[0]/np.sqrt(27))
print('Tower PASS | 4..27 channels | max lift error',np.max(abs(arrival-lift)))
