"""K-SCSL. Independent checks of identities and explicitly marked extensions.
Run with Python 3 and NumPy. No fits or searches for fractions.
"""
import numpy as np
from numpy.linalg import eigvalsh, norm
from fractions import Fraction

def eq(a, b):
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)

# Construct both families of roots directly.
i, j = np.triu_indices(8, 1)
E = np.eye(8)
R = np.vstack([E[i]+E[j], E[i]-E[j]])
bits = (np.arange(128)[:,None] >> np.arange(7)) & 1
s = 1 - 2*bits
R = np.vstack([R, -R, np.c_[s, s.prod(axis=1)]/2])
eq(R.shape, (240,8))
eq((R*R).sum(1), 2)
eq(R.T@R, 60*E)
Q = E.copy()
Q[5:,5:] = 1/3
eq(Q@Q,Q)
parallel = R@Q
e6 = np.isclose(norm(R-parallel,axis=1),0)
a2 = np.isclose(norm(parallel,axis=1),0)
mixed = ~(e6|a2)
eq([e6.sum(),a2.sum(),mixed.sum()],[72,6,162])
eq(np.unique(np.round((R-parallel)[mixed],10),axis=0,return_counts=True)[1], [27]*6)
# S is the centered simplex of Part II, in row convention.
S = np.vstack([np.eye(4), np.full(4,(1-np.sqrt(5))/4)])
S -= S.mean(0)
eq(S.T@S,np.eye(4))
eq(S@S.T,np.eye(5)-np.ones((5,5))/5)
P = np.eye(3,4)
Y = (parallel[:,:4] @ S.T) @ S @ P.T
X, counts = np.unique(np.sign(np.round(Y,12)),axis=0,return_counts=True)
shell = (X*X).sum(1).astype(int)
eq(X.shape,(27,3))
eq(counts,np.array([40,10,1,16])[shell])
eq(np.bincount(shell,weights=counts),[40,60,12,128])
print("E8 -> center, ports, edges, corners:", np.bincount(shell,weights=counts))
I = np.eye(27)
J = I[::-1]
eq(J@X,-X)
odd = (I-J)/2
center = I[13]
boundary = I-np.outer(center,center)
ports = np.diag((shell==1).astype(float))
edges = np.diag((shell==2).astype(float))
ranks = [round(np.trace(odd)),int(e6.sum())]
ranks.append(267-sum(ranks))
eq(ranks,[13,72,182])
print('Ranks under the stated sector rule:', ranks)
# Tilt for the given pentatope perturbation, and a new oriented boundary term.
v = np.array([1.,-1.,0.,0.])/np.sqrt(2)
w = np.array([1.,3.,9.])/np.sqrt(91)
target = np.r_[w,1.]/np.sqrt(2)
h = v-target
U = np.eye(4)-2*np.outer(h,h)/(h@h)
u = U[:,3]
T = P@U
eq(T@u,0)
eq(T@T.T,np.eye(3))
eq(T@S.T@np.array([3,1,2,2,2]),w)
labels = X@w
eq(np.sort(labels)*np.sqrt(91),np.arange(-13,14))
eq(labels@labels,18)
print('Axis u:',u,'minimum gap:',np.diff(np.sort(labels)).min())
# Original graph, no interface self-energy included.
A = (np.abs(X[:,None,:]-X[None,:,:]).sum(2)==1).astype(float)
L = np.diag(A.sum(1))-A
eq(A.sum(),108)
eq(L@X,X)
lam = eigvalsh(L)
eq(np.unique(np.round(lam,10),return_counts=True)[1],[1,3,3,4,6,3,3,3,1])
print('L spectrum:',np.round(lam,8))
def H(x,k):  # units mu=1, k=c0**2/mu**2
    return k*L+np.diag(15*x**4-12*x**2+1)
def grad(x,k):
    return k*L@x+x*(x*x-1)*(3*x*x-1)
ones = np.ones(27)
vac = H(ones,1)
eq(eigvalsh(vac),4+lam)
eq(vac@J,J@vac)
def traced(M,B,C):
    return Fraction(round(np.trace(B@M)),round(np.trace(C@M)))
D = vac-H(0*ones,1)
eq(D,3*I)
print('Projected curvature contrasts:',traced(D,ports,boundary),traced(D,odd,edges))
print('Same observables on full vacuum Hessian:',traced(vac,ports,boundary),traced(vac,odd,edges))
# Exact discrete planar wall on the strong-pinning branch. Illustrative k only.
k = 1/4
a = np.sqrt((2+np.sqrt(1-3*k))/3)
wall = a*X[:,0]
eq(grad(wall,k),0)
B = H(wall,k)
b = np.array([[1.,-1,0],[-1,2,-1],[0,-1,1]])
t = 15*a**4-12*a**2+1
longitudinal = k*b+np.diag([t,1,t])
ell = eigvalsh(longitudinal)
transverse = np.add.outer([0,1,3],[0,1,3])
eq(eigvalsh(B),np.sort((ell[:,None,None]+k*transverse).ravel()))
assert eigvalsh(B)[0]>0
print('Wall residual, min/max eigenvalues:',norm(grad(wall,k)),eigvalsh(B)[[0,-1]])
# Additional oriented quadratic coupling (not in Part II).
anisotropy = np.diag(labels)
eq(J@anisotropy@J,-anisotropy)
eq(len(np.unique(np.round(labels[shell>0],10))),26)
print('Checks passed. No identification of projector traces with physical constants assumed.')
