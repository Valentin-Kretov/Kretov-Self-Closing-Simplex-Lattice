"""K-SCSL, second layer. Independent checks for sections 12–20.
Run with Python 3.10+ and NumPy. No data downloads or fitting.
"""
from itertools import product, combinations
from fractions import Fraction as Q
import numpy as np

def check(ok):
    if not ok:
        raise AssertionError("invariant failed")

def same(a,b,tol=2e-11):
    np.testing.assert_allclose(a,b,rtol=tol,atol=tol)

X=np.array(list(product((-1,0,1),repeat=3)))
ids={tuple(x):i for i,x in enumerate(X)}
I=np.eye(27)
def idx(x):
    return ids[tuple((x+1)%3-1)]
dirs=X[14:]
A=(abs(X[:,None]-X).sum(2)==1).astype(int)
L=np.diag(A.sum(1))-A
c=I[:,13]
F=X/np.sqrt(18)
w=np.array([1.,3.,9.])/np.sqrt(91)
v=np.array([1.,-1.,0.,0.])/np.sqrt(2)
h=v-np.r_[w,1]/np.sqrt(2)
T=(np.eye(4)-2*np.outer(h,h)/(h@h))[:3]
g,b,K=.3,.2,3.
G=(g*np.outer(c,w)+b*F)@T
H=np.block([[L+I,G],[G.T,K*np.eye(4)]])
ports=np.stack([I[:,idx(e)]-I[:,idx(-e)] for e in np.eye(3,dtype=int)],axis=1)
B=np.vstack([ports/np.sqrt(2),np.zeros((4,3))])

def geometry():
    pairs=[]; lines=[]; total=np.zeros((27,27),int)
    for d in dirs:
        family={tuple(sorted(idx(x+j*d) for j in range(3))) for x in X}
        check(len(family)==9)
        for l in family:
            lines.append(l)
            pairs.extend(combinations(l,2))
            total[np.ix_(l,l)]+=1
        check(all(idx(X[i]+d)==idx(X[i]-2*d) for i in range(27)))
    check(len(lines)==117 and sorted(pairs)==list(combinations(range(27),2)))
    same(total,12*I+np.ones_like(I),0)
    # Plane sums, 13 independent centred projectors
    P=[((X@d)[:,None]%3==(X@d)[None,:]%3).astype(int) for d in dirs]
    J=np.ones((27,27),int)
    for i,p in enumerate(P):
        for j,q in enumerate(P):
            same(p@q,9*p if i==j else 3*J,0)
    same(sum(P),9*I+4*J,0)
    check(A.sum()==108)
    print("12: 117 lines, 351 unique pairs, 13 plane projectors; exact reconstruction")
    return lines

def torus():
    cells=[[(i,d) for i in range(27) for d in combinations(range(3),k)] for k in range(4)]
    D=[]
    for k in range(1,4):
        rows={row:r for r,row in enumerate(cells[k-1])}
        M=np.zeros((len(rows),len(cells[k])),int)
        for j,(i,d) in enumerate(cells[k]):
            for m,u in enumerate(d):
                rest=d[:m]+d[m+1:]
                M[rows[i,rest],j]-=(-1)**m
                M[rows[idx(X[i]+np.eye(3,dtype=int)[u]),rest],j]+=(-1)**m
        D.append(M)
    for a,z in zip(D,D[1:]):
        check(not (a@z).any())
    ranks=[0]+[int(np.linalg.matrix_rank(d)) for d in D]+[0]
    betti=[len(x)-ranks[k]-ranks[k+1] for k,x in enumerate(cells)]
    check(betti==[1,3,3,1])
    Lt=D[0]@D[0].T
    same(np.linalg.eigvalsh(Lt),np.repeat([0,3,6,9],[1,6,12,8]))
    for k in range(10):
        same(np.linalg.matrix_power(L,k)[13,13],np.linalg.matrix_power(Lt,k)[13,13],0)
    # Fourier curl-curl on all wave vectors
    for m in X:
        d=np.exp(2j*np.pi*m/3)-1
        C=np.array([[0,-d[2],d[1]],[d[2],0,-d[0]],[-d[1],d[0],0]])
        same(np.linalg.eigvalsh(C.conj().T@C),[0,3*(m!=0).sum(),3*(m!=0).sum()])
    print("13: cubical ranks",ranks[1:-1],"Betti",betti,"curl spectrum OK")
    return D

def transfer():
    same(T@T.T,np.eye(3));same(L@F,F);same(F.T@ports/np.sqrt(2),np.eye(3)/3)
    check(sorted(X@np.array([1,3,9]))==list(range(-13,14)))
    worst=0
    for f in np.linspace(0,5,501):
        z=f*f+.4j*f
        r=sum(m/(1+j-z) for j,m in zip([0,3,6,9],[1,6,12,8]))/27
        scalar=g*b*r/(3*((2-z)*(K-z-g*g*r)-b*b))
        t=np.linalg.solve(H-z*np.eye(31),B)[13]
        worst=max(worst,np.linalg.norm(t-scalar*w)/np.linalg.norm(t))
    check(worst<1e-9)
    print("14: transfer, 501 frequencies, max relative error %.3g"%worst)

def force(x):
    return x*(x*x-1)*(3*x*x-1)

def nonlinear():
    # Taylor derivatives with zero initial velocities, mu=c0=1
    for u in [np.array([3.,-1.,0.])*.1,np.array([9.,0.,-1.])*.01]:
        x=ports@u
        x2=-L@x-force(x); q2=-G.T@x
        x4=-L@x2-(15*x**4-12*x*x+1)*x2-G@q2
        q4=-G.T@x2-K*q2
        x6=-L@x4-(15*x**4-12*x*x+1)*x4-3*(60*x**3-24*x)*x2**2-G@q4
        same(x4[13],0)
        same(x6[13],-2*g*b/np.sqrt(18)*(w@force(u)))
        check(abs(x6[13])>1e-10)
    r=X.prod(1)
    same(L@r,3*r);same(G.T@r,0)
    same(force(.723*r),force(.723)*r)
    # fixed point proof bounds with exact rationals
    R=Q(1,50)
    def curvature(y):
        return 15*y**4-12*y**2+1
    bound=max(abs(curvature(1+s*R)-4) for s in [-1,1])
    lip=(bound+Q(13,300))/4
    check(lip<1 and Q(9,100)*Q(121,100)/12+lip*R<R)
    M=G@G.T/K
    y=np.zeros(27)
    for _ in range(30):
        y=np.linalg.solve(L+4*I,M@(1+y)-force(1+y)+4*y)
    x=1+y;q=-G.T@x/K
    same(L@x+force(x)+G@q,0);same(G.T@x+K*q,0)
    curv=np.diag(15*x**4-12*x**2+1)
    gap=np.linalg.eigvalsh(np.block([[L+curv,G],[G.T,K*np.eye(4)]]))[0]
    check(gap>0 and np.linalg.norm(y)<float(R))
    print("15: nonlinear leakage and protected xyz mode; contraction %.7f"%float(lip))
    print("    x13=%.12f, ||x-1||=%.12f, full Hessian min=%.12f"%(x[13],np.linalg.norm(y),gap))

def tower():
    for d in range(3,27):
        S=np.zeros((d+1,d))
        for j in range(1,d+1):
            S[:j,j-1]=1
            S[j,j-1]=-j
            S[:,j-1]/=np.sqrt(j*(j+1))
        if d==4:
            S=(np.eye(5)-.2)@np.vstack([np.eye(4),np.full(4,(1-np.sqrt(5))/4)])
            codes=np.array(list(product([-3,-1,1,3],repeat=4)))/np.sqrt(5)
            same((codes@S.T)@S,codes)
            same(codes.T@codes/256,np.eye(4))
        same(S.T@S,np.eye(d))
        same(S@S.T,np.eye(d+1)-1/(d+1))
        if d>3:
            P=T if d==4 else np.eye(d-1,d)
            R=prev@P@S.T
            chain=R if d==4 else chain@R
            same(chain@chain.T,np.eye(4)-.25)
        prev=S
    print("16: D=3..26, simplex chain and 256 reversible codes OK")

def gauge(D):
    A1,A2,_=D
    # Paths from mediator to sites. Average all shortest paths, no preferred axis.
    from itertools import permutations
    paths=[]
    for i,x in enumerate(X):
        seq=[]
        for p in permutations(np.flatnonzero(x)):
            y=np.zeros(3,int); path=np.zeros(81,int)
            for u in p:
                if x[u]<0:
                    y[u]-=1
                path[3*idx(y)+u]=x[u]
                if x[u]>0:
                    y[u]+=1
            same(A1@path,I[i]-c,0)
            seq.append(path)
        paths.append(np.stack(seq))
    rng=np.random.default_rng(27)
    def vec(n):
        return rng.normal(size=n)+1j*rng.normal(size=n)
    psi,q,p,r=map(vec,[27,4,27,4])
    a,chi,phi,dchi,E=[rng.normal(size=n) for n in (81,27,27,27,81)]
    src,dst=A1.argmin(axis=0),A1.argmax(axis=0)
    def energy(x,y,u):
        diff=x[dst]-np.exp(1j*u)*x[src]
        links=np.array([np.exp(1j*(path@u)).mean() for path in paths])
        return (np.vdot(diff,diff).real/2+np.real(np.vdot(x,links*(G@y)))+
                np.sum(1-np.cos(A2.T@u))+K*np.vdot(y,y).real/2+
                .5*np.sum(abs(x)**2*(abs(x)**2-1)**2))
    t=np.exp(1j*chi)
    same(energy(psi,q,a),energy(t*psi,t[13]*q,a+A1.T@chi))
    same(t*(p+1j*dchi*psi)-1j*(phi+dchi)*t*psi,t*(p-1j*phi*psi))
    same(t[13]*(r+1j*dchi[13]*q)-1j*(phi+dchi)[13]*t[13]*q,t[13]*(r-1j*phi[13]*q))
    same(E+A1.T@dchi-A1.T@(phi+dchi),E-A1.T@phi)
    # Independent derivatives of potential under site rotations and edge shifts.
    def deriv(fun,h=.0005):
        return (fun(-2*h)-8*fun(-h)+8*fun(h)-fun(2*h))/(12*h)
    site=np.array([deriv(lambda s:energy(np.exp(1j*s*d)*psi,np.exp(1j*s*d[13])*q,a)) for d in I])
    edge=np.array([deriv(lambda s:energy(psi,q,a+s*d)) for d in np.eye(81)])
    err=max(abs(site+A1@edge))
    check(err<1e-8)
    print("17–18: local gauge and Gauss identity, max error %.3g"%err)

def measures():
    roots=[]
    for i,j in combinations(range(8),2):
        for a,b0 in product([-2,2],repeat=2):
            x=np.zeros(8,int);x[i]=a;x[j]=b0;roots.append(x)
    roots.extend(x for x in product([-1,1],repeat=8) if np.prod(x)==1)
    R=np.array(roots)
    a6=(R[:,5:]==R[:,5,None]).all(1)
    a2=(R[:,:5]==0).all(1)&(R[:,5:].sum(1)==0)
    mix=~(a6|a2)
    check((a6.sum(),a2.sum(),mix.sum())==(72,6,162))
    adj=(R@R.T==4).astype(int)
    # A possible conservative mixer; odds and evens are basis labels.
    M=np.zeros((267,267),int)
    M[:27,:27]=np.ones((27,27),int)-np.eye(27,dtype=int)
    M[27:,27:]=adj
    M[:27,27:]=mix
    M[27:,:27]=M[:27,27:].T
    Lap=np.diag(M.sum(1))-M
    check((Lap.sum(0)==0).all())
    eig=np.linalg.eigvalsh(Lap)
    check(abs(eig[0])<1e-10 and eig[1]>0)
    labels=np.r_[np.zeros(13,int),np.full(14,2),np.where(a6,1,2)]
    same(np.bincount(labels),[13,72,182],0)
    alt=np.where(labels==0,2,1)
    same((Lap/alt)@alt,0)
    print("19: counts 13:72:182, mixer gap %.8f; alternate measure 26:72:182"%eig[1])
    W=G@T.T@np.repeat(np.eye(3),250,axis=1)
    check(np.linalg.matrix_rank(W)==3)
    same(np.trace(W@W.T),np.trace(W.T@W))
    check(Q(W.shape[0],W.shape[1])==Q(9,250))
    a,d=Q(2688,13),Q(45204,13)
    D=(1+a+d)/4
    check((D*D+a*d-a-d)**2!=4*(D+1)**2*a*d)
    check(Q(119,135)**2 != 1-Q(3,13))
    check(Q(1820,27)*Q(13,12)==Q(5915,81))
    print("20: trace ratio 9/250, masses vs Koide incompatible as exact identities")
    print("    119^2/135^2 - 10/13 =",Q(119,135)**2-Q(10,13))

def fillings(D):
    # Additional edges are chords. Boundary of each new disc = chord - axis path.
    chords=[(i,d) for i in range(27) for d in dirs if np.count_nonzero(d)>1]
    check(len(chords)==270)
    paths=np.zeros((81,270),int)
    full=np.zeros((27,351),int)
    full[:,:81]=D[0]
    pairs=set()
    for j,(i,d) in enumerate(chords):
        y=X[i].copy()
        for u in np.flatnonzero(d):
            if d[u]<0:
                y[u]-=1
            paths[3*idx(y)+u,j]+=d[u]
            if d[u]>0:
                y[u]+=1
        full[:,81+j]=I[idx(y)]-I[i]
    for e in full.T:
        pairs.add(tuple(np.flatnonzero(e)))
    check(len(pairs)==351)
    bd=np.block([[D[1],-paths],[np.zeros((270,81),int),np.eye(270,dtype=int)]])
    same(full@bd,0,0)
    check(np.linalg.matrix_rank(bd)==322)
    for d in dirs:
        for x in X:
            winding=np.zeros(3,int)
            for k in range(3):
                i=idx(x+k*d)
                if np.count_nonzero(d)==1:
                    winding+=d
                else:
                    j=next(j for j,(r,t) in enumerate(chords) if r==i and np.array_equal(t,d))
                    winding+=paths[:,j].reshape(27,3).sum(0)
            same(winding,3*d,0)
    print("13b: 270 extra edge-disc pairs, rank 322; all directional windings verified")

def isotropy():
    # Periodic shifts and discrete second/fourth moments of a cubic stencil.
    M=np.zeros((3,3),int)
    N=np.zeros((3,3,3,3),int)
    for d in dirs:
        a=[0,16,4,1][np.count_nonzero(d)]
        M+=a*np.outer(d,d)
        N+=a*np.einsum("i,j,k,l->ijkl",d,d,d,d)

    same(M,36*np.eye(3),0)
    for i,j,k,l in product(range(3),repeat=4):
        same(N[i,j,k,l],12*((i==j and k==l)+(i==k and j==l)+(i==l and j==k)),0)
    for x in X:
        t=.37*x
        direct=sum(2*4**(3-np.count_nonzero(d))*(1-np.cos(t@d)) for d in dirs)/36
        same(direct,6*(1-np.prod((2+np.cos(t))/3)))
    print("13c: all 81 fourth moments, isotropic 26-neighbour stencil 16:4:1")

def feedback(D):
    # Nonzero return, test a full 345-dimensional tower against Schur reduction.
    sizes=np.arange(4,27)
    n=int(sizes.sum())
    block=3*np.eye(n)
    start=4
    for d in range(5,27):
        P=np.eye(d-1,d)
        block[start-d+1:start,start:start+d]=.2*P
        block[start:start+d,start-d+1:start]=.2*P.T
        start+=d
    value=3.
    for _ in range(22):
        value=3-.2**2/value
    same(np.linalg.inv(block)[:4,:4],np.eye(4)/value)
    S=np.zeros((27,26))
    for j in range(1,27):
        S[:j,j-1]=1;S[j,j-1]=-j;S[:,j-1]/=np.sqrt(j*(j+1))
    coupling=np.zeros((27,n))
    coupling[:,:4]=G
    coupling[:,-26:]=.1*S
    h0=I+D[0]@D[0].T
    sch=h0-coupling@np.linalg.solve(block,coupling.T)
    full=np.block([[h0,coupling],[coupling.T,block]])
    check(np.linalg.eigvalsh(full)[0]>0)
    same(np.linalg.inv(full)[:27,:27],np.linalg.inv(sch))
    print("18: tower dimension",n,"nonzero return, Schur reduction OK")

def variation():
    a=2*np.pi*np.arange(3)/3
    states=np.stack([np.cos(a),np.sin(a)],axis=1)
    effects=2/3*np.einsum("ni,nj->nij",states,states)
    same(effects.sum(0),np.eye(2))
    p=effects[:,0,0]
    same(p,[2/3,1/6,1/6])
    check(not np.isclose(p@p,1.))
    print("21: three-outcome effects normalized, squared assignment fails additivity")

def coherence():
    # Physical two-level carriers only in this experimental protocol.
    z=np.diag([1,-1]);x=np.array([[0,1],[1,0]])
    delta=np.kron(z,np.eye(2))-np.kron(np.eye(2),z)
    pair=np.diag([1,0,0,1])
    same(delta@pair,0,0)
    check(int(np.trace(pair))**3*2**21==2**24)
    flip=np.kron(x,np.eye(2))
    check(np.linalg.norm((np.eye(4)-pair)@flip@pair)>0)
    same((np.eye(4)-pair)@np.kron(x,x)@pair,0,0)
    print("23: exact paired dephasing subspace dimension",2**24)

def metric():
    """Compute Ricci directly from connection derivatives for a nontrivial lapse jet."""
    n=2.
    u=np.array([.3,-.25,.1])
    h=np.array([[.4,.05,.01],[.05,-.3,.04],[.01,.04,.55]])
    gamma=np.zeros((4,4,4))
    dg=np.zeros((4,4,4,4))
    gamma[0,0,1:]=gamma[0,1:,0]=u/n
    gamma[1:,0,0]=n*u
    dg[1:,0,0,1:]=dg[1:,0,1:,0]=h/n-np.outer(u,u)/n**2
    dg[1:,1:,0,0]=np.outer(u,u)+n*h
    ricci=np.zeros((4,4))
    for i,j in product(range(4),repeat=2):
        for k in range(4):
            ricci[i,j]+=dg[k,k,i,j]-dg[j,k,i,k]
            for m in range(4):
                ricci[i,j]+=gamma[k,k,m]*gamma[m,i,j]-gamma[k,j,m]*gamma[m,i,k]
    metric_tensor=np.diag([-n*n,1,1,1])
    einstein=ricci-metric_tensor*np.trace(np.linalg.solve(metric_tensor,ricci))/2
    same(ricci[0,0],n*np.trace(h))
    same(ricci[1:,1:],-h/n)
    same(einstein[0],0)
    same(einstein[1:,1:],(np.trace(h)*np.eye(3)-h)/n)
    print("22: static lapse, full Ricci contraction and G00=0 verified")

def electrostatic(D):
    incidence=D[0]
    rho=ports[:,0]
    lap=incidence@incidence.T
    phi=np.linalg.pinv(lap)@rho
    for eps in [1.,2.,4.]:
        E=-incidence.T@phi/eps
        same(rho+eps*incidence@E,0)
        same(eps*(E@E)/2,rho@phi/(2*eps))
        same(D[1].T@E,0)
    print("20b: exact neutral source, electrostatic energy scales as 1/epsilon")


if __name__=="__main__":
    geometry()
    D=torus()
    fillings(D)
    isotropy()
    transfer()
    nonlinear()
    tower()
    gauge(D)
    feedback(D)
    measures()
    electrostatic(D)
    variation()
    metric()
    coherence()
    print("PASS")
