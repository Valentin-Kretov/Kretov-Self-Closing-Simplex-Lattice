"""Verification of the extension of section 26; Python 3 + NumPy."""
import csv
from collections import Counter
import numpy as np
from spectrum27 import HERE, PORTS, E, X, P, matrix, top, relations, axial, completed, require
from kscsl26 import triple, mixed_label, layer, scale
from itertools import combinations

def eight(r,s):
    i=np.arange(len(r))
    require(np.array_equal(r[r[r[r]]],i) and np.array_equal(s[s],i)
            and np.array_equal(r[s[r[s]]],i),"square group")
    return np.array([i,r,r[r],r[r[r]],s,r[s],r[r[s]],r[r[r[s]]]])

def site(a,b,c,d):
    return np.array([X.index(((a*x+b*y)%3,(c*x+d*y)%3,((a*d-b*c)*z)%3)) for x,y,z in X])

def frames(n):
    return [f for f in combinations(range(13),3) if triple(*(P[i] for i in f))
            and len({layer(P[i]) for i in f if i})==n]

def action(site_group,F):
    def axis(p):
        u,v,w=p
        return P.index(scale(u or v or w,p))
    rows=[]
    for perm in site_group:
        h=[axis(X[perm[X.index(p)]]) for p in P]
        rows.append([F.index(tuple(sorted(h[k] for k in f))) for f in F])
    return np.array(rows)

def fixed(H):
    return (H==H[0]).sum(1).tolist()

def orbit_hist(H):
    counts=Counter(len(set(row)) for row in H.T)
    return {k:int(counts[k]//k) for k in sorted(counts)}

def maps(A,B):
    """Enumerate all equivariant bijections, orbit by orbit."""
    match=np.full(A.shape[1],-1)
    def extend():
        if match.min()>=0:
            yield match.copy()
            return
        i=np.flatnonzero(match<0)[0]
        for j in range(len(match)):
            if j not in match and np.array_equal(A[:,i]==i,B[:,j]==j):
                match[A[:,i]]=B[:,j]
                yield from extend()
                match[A[:,i]]=-1
    yield from extend()

def main():
    H=eight(site(0,-1,1,0),site(1,0,0,-1))
    M,denom,_=top(matrix(PORTS))
    R,_=relations(M)
    V=completed(M,R)
    lookup={tuple(v):i for i,v in enumerate(V)}
    # Permute site coordinates, optionally with determinant sign
    for signed in (False,True):
        rot=np.array([[lookup[tuple(((-1 if signed and j>=4 else 1)*v)[np.argsort(g)])]
                       for v in V] for j,g in enumerate(H)])
        gram=V@V.T
        for g in rot:
            require(np.array_equal(gram[np.ix_(g,g)],gram),"Gram")
        print("signed",signed,"E6",fixed(rot[:,:72]),"A2",fixed(rot[:,72:78]),"mixed",fixed(rot[:,78:]))
    F=frames(3)
    B=action(H,F)
    D=frames(2)
    C=action(H,D)
    print("162 frames fixed",fixed(C),"orbits",orbit_hist(C))
    require(orbit_hist(C)=={1:2,2:2,4:11,8:14},"odd number of 4-orbits")
    require(min(fixed(C))>0,"every element fixes a frame")
    print("72 frames fixed",fixed(B))
    with (HERE/'ports.csv').open(encoding='utf-8') as fp:
        rows=list(csv.DictReader(fp))
    def data(s):
        return tuple(map(int,s.split()))
    require([tuple(P.index(data(row['axis_'+str(j)])) for j in [1,2,3]) for row in rows]==F,"order")
    roots26=np.array([data(row['root_times_3']) for row in rows])
    # Canonical 27 projected weights from the mixed roots of the previous section
    mixed=np.array([mixed_label(tuple(P[i] for i in f),tuple(sorted({layer(P[i]) for i in f if i}))) for f in D])
    def proj(x):
        return tuple(x[:9]*np.sign(next(v for v in x[9:] if abs(v)==2)))
    weights=np.array(sorted(set(map(proj,mixed))))
    require(weights.shape==(27,9),"27 weights")
    # Use scalar products with spanning roots. No choice of floating coordinates.
    pairing=weights@roots26[:,:9].T
    target={tuple(row):j for j,row in enumerate(pairing)}
    require(len(target)==27,"unique signatures")
    K=np.array([[target[tuple(((-1 if i>=4 else 1)*row)[np.argsort(g)])] for row in pairing]
                for i,g in enumerate(B)])
    W=weights@weights.T
    valid=[q for q in maps(H,K) if np.array_equal(W[np.ix_(q,q)],M*3)]
    require(len(valid)>0,"exact equivariant weight map")
    print("maps preserving action and Gram:",len(valid))
    q=valid[0]
    # Carry every old E6 root to the new site construction, keeping old labels
    require(not (pairing%3).any(),"root coordinates")
    transported=pairing[q,:].T*2//3
    require(all(tuple(v) in lookup for v in transported),"E6")
    ids=np.array([lookup[tuple(v)] for v in transported])
    require(sorted(ids)==list(range(72)),"E6 bijection")
    require(np.array_equal(transported@transported.T,24*(roots26@roots26.T)),"E6 Gram")
    for g,h in zip(rot,B):
        require(np.array_equal(ids[h],g[ids]),"E6 exact equivariance")
    # Use same orthogonal identification for the last A2 and all mixed roots.
    indices=[]
    U=axial(M)
    oldU=3*np.eye(3,dtype=int)-1
    invq=np.argsort(q)
    for v in mixed:
        i=target[tuple(np.array(proj(v))@roots26[:,:9].T)]
        sign=np.sign(next(a for a in v[9:] if abs(a)==2))
        j=np.flatnonzero(np.abs(v[9:])==2)[0]
        indices.append(lookup[tuple(sign*(2*M[invq[i]]+U[j]))])
    ext=np.array([np.r_[np.zeros(9,int),oldU[i]-oldU[j]] for i in range(3) for j in range(3) if i!=j])
    ext_ids=[lookup[tuple(U[i]-U[j])] for i in range(3) for j in range(3) if i!=j]
    old=np.vstack([roots26,ext,mixed])
    perm=np.r_[ids,ext_ids,indices]
    require(sorted(perm)==list(range(240)),"all roots")
    require(np.array_equal(V[perm]@V[perm].T,24*(old@old.T)),"complete Gram")
    print("old E6 mapping and 240×240 Gram preserved; mixed labels not equivariant")
    with (HERE/'bridge.csv').open('w',newline='',encoding='utf-8') as fp:
        w=csv.writer(fp)
        w.writerow(['id_27','sector','old_axes_indices','old_vector_times_3'])
        for i,k in enumerate(perm):
            f=F[i] if i<72 else () if i<78 else D[i-78]
            w.writerow([k,'E6' if i<72 else 'A2' if i<78 else 'mixed',' '.join(map(str,f)),
                        ' '.join(map(str,old[i]))])
    print("PASS")

if __name__=="__main__":
    main()
