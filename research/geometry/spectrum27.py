"""K-SCSL §27. Integer spectral certificates from the port rule."""
from collections import Counter
import csv
from itertools import combinations, product
from math import gcd
from pathlib import Path
import numpy as np
from kscsl26 import P, X, E, J, Z, O, add, scale, triple, layer, matrix, require

HERE=Path(__file__).parent
PORTS=(Z,P[1],P[4])


def vanish(A):
    """First exact dependence among e, Ae, ...; verify on the full matrix."""
    basis=[]
    v=E[0].copy()
    for i in range(10):
        row=list(map(int,v))+[int(i==k) for k in range(10)]
        for pivot,b in basis:
            if row[pivot]:
                row=[b[pivot]*x-row[pivot]*y for x,y in zip(row,b)]
                d=gcd(*row)
                row=[x//d for x in row]
        j=next((k for k in range(27) if row[k]),None)
        if j is None:
            c=row[27:28+i]
            require(abs(c[-1])==1,"monic")
            return [x//c[-1] for x in c]
        basis.append((j,row))
        v=A@v
    raise ArithmeticError("increase polynomial search bound")


def top(A):
    """Orthogonal projection onto ker(A+3I), normalized to primitive integers."""
    c=vanish(A)
    out=[1]
    for v in reversed(c[1:-1]):
        out.append(v-3*out[-1])
    require(c[0]==3*out[-1],"factor")
    M=O.copy()
    d=0
    for v in out:
        M=M@A+v*E
        d=-3*d+v
    require(d!=0 and not ((A+3*E)@M).any(),"annihilator")
    g=gcd(*map(int,M.flat))
    if d<0:
        g=-g
    M=M//g
    d=d//g
    require(np.array_equal(M@M,d*M) and np.array_equal(M,M.T),"projector")
    return M,d,tuple(c)


def lines():
    return sorted({tuple(sorted(X.index(add(x,scale(t,p))) for t in range(3)))
                   for x in X for p in P})


def relations(M):
    """The shortest nonzero differences of rows of the orthogonal projection."""
    smallest=max(x for x in M[0] if x<M[0,0])
    pairs=np.argwhere(M==smallest)
    roots=sorted({tuple(M[i]-M[j]) for i,j in pairs})
    return np.array(roots),pairs


def atlas():
    hist=Counter()
    polynomials=set()
    with (HERE/'spectrum.csv').open('w',newline='',encoding='utf-8') as fp:
        w=csv.writer(fp)
        w.writerow(['axis_1','axis_2','axis_3','period','rank','distinct_sites','short_vectors','has_Z'])
        for frame in combinations(P,3):
            if not triple(*frame):
                continue
            A=matrix(frame)
            M,d,polynomial=top(A)
            polynomials.add(polynomial)
            r=int(np.trace(M))//d
            require(np.trace(M)==r*d,"rank")
            R,pairs=relations(M)
            A4=np.linalg.matrix_power(A,4)%3
            require(np.array_equal(A4,J) or not A4.any(),"fourth")
            period=27 if A4.any() else 9
            tag=(period,r,len(set(map(tuple,M))),len(R),Z in frame)
            hist[tag]+=1
            w.writerow([' '.join(map(str,v)) for v in frame]+list(tag))
            if r==6:
                require(np.array_equal(M%3,A4),"ternary recovery")
    print("operator polynomials: ascending powers",sorted(polynomials))
    print("frame classification (period, rank, distinct projections, short vectors, includes Z)")
    for k,n in sorted(hist.items()):
        print(k,n)
    require(sum(hist.values())==234,"all bases")


def geometry():
    A=matrix(PORTS)
    M,d,p=top(A)
    require(d==18 and np.array_equal(M%3,np.linalg.matrix_power(A,4)%3),"reduction")
    R,pairs=relations(M)
    require(Counter(Counter(tuple(M[i]-M[j]) for i,j in pairs).values())=={6:72},"multiplicity")
    C=(M==-2).astype(int)
    require(np.array_equal(C@C,5*E-4*C+5*J),"degree ten graph")
    require(np.array_equal(M,3*E-3*C+J),"projector identity")
    require((C>=A).all(),"port edges")
    for i,x in enumerate(X):
        for j,y in enumerate(X):
            g=add(scale(-1,x),y)
            require(bool(C[i,j])==(i!=j and (g[:2]==(0,0) or g[2]==0)),"incidence")
    tr=lines()
    zero=[l for l in tr if not M[list(l)].sum(0).any()]
    require(len(zero)==45 and len(tr)==117,"line counts")
    require({a for l in zero for a in combinations(l,2)}==set(map(tuple,np.argwhere(np.triu(C)))),"triangles")
    require(np.array_equal(M@M.T,18*M),"scale")
    # W_i=M_i / sqrt(54).  Derived Gram = M/3.
    with (HERE/'sites.csv').open('w',newline='',encoding='utf-8') as fp:
        w=csv.writer(fp)
        w.writerow(['x','y','z','10_neighbors_by_row_index','M_row'])
        for i,x in enumerate(X):
            w.writerow([*x,' '.join(map(str,np.flatnonzero(C[i]))),' '.join(map(str,M[i]))])
    U=axial(M)
    require(not (U@A@U.T).any() and np.array_equal(U@A@A,3*U),"two branches")
    require(not (U@A@M).any(),"orthogonality against E6")
    # In either branch the numerator U +/- U A/sqrt(3) has twice the Gram of U.
    require(np.array_equal(3*U@U.T+U@A@A@U.T,6*U@U.T),"metric")
    require(np.array_equal(3*U@U.T-U@A@A@U.T,O[:3,:3]),"mutual orthogonality")
    print("A^2 U^t=3 U^t, U A U^t=0, both invariant 8-spaces certified")
    print("M = 18*projector, A*M=-3*M, M mod 3 = A^4 mod 3, 45+72 lines, 135+216 pairs")
    return M,R


def axial(M):
    # Project the two centered contrasts of the central subgroup into P-perp.
    indices=[X.index(scale(t,Z)) for t in range(3)]
    Y=(3*np.eye(3,dtype=int)-1)@E[indices]@(18*E-M)
    require(not (Y%3).any(),"axial integrality")
    U=Y//3
    require(not (U@M).any() and np.array_equal(U@U.T,216*np.eye(3,dtype=int)-72),"axial metric")
    return U


def completed(M,R):
    """All 240 vectors now live on the original 27 sites, in units of 1/sqrt(216)."""
    U=axial(M)
    ext=[U[i]-U[j] for i,j in product(range(3),repeat=2) if i!=j]
    mixed=[s*(2*w+u) for s in (1,-1) for w in M for u in U]
    V=np.vstack([2*R,ext,mixed])
    with (HERE/'roots.csv').open('w',newline='',encoding='utf-8') as fp:
        w=csv.writer(fp)
        w.writerow(['id','sector']+['site_'+str(i) for i in range(27)])
        for i,v in enumerate(V):
            w.writerow([i,'E6' if i<72 else 'A2' if i<78 else 'mixed',*v])
    return V


def verify(V,arms):
    G=V@V.T
    require(not (G%216).any(),"integral products")
    G//=216
    pool=set(map(tuple,V))
    require(len(pool)==len(V) and (G.diagonal()==2).all(),"norms")
    for j in range(len(V)):
        require(all(tuple(x) in pool for x in V-G[:,j,None]*V[j]),"root reflection")
    pos=[i for i,v in enumerate(V) if next(x for x in v if x)>0]
    sums={tuple(V[i]+V[j]) for i,j in combinations(pos,2)}
    ids=[i for i in pos if tuple(V[i]) not in sums]
    D=2*np.eye(len(ids),dtype=int)-G[np.ix_(ids,ids)]
    require(((D==0)|(D==1)).all() and D.sum()==2*(len(ids)-1),"tree")
    center,=np.flatnonzero(D.sum(1)==3)
    lengths=[]
    for i in np.flatnonzero(D[center]):
        seen={center}
        todo=[i]
        while todo:
            k=todo.pop()
            if k not in seen:
                seen.add(k)
                todo.extend(np.flatnonzero(D[k]))
        lengths.append(len(seen)-1)
    require(sorted(lengths)==arms,"diagram")
    require(np.array_equal(G@G,len(V)*2//len(ids)*G),"rank")
    print("roots",len(V),"rank",len(ids),"reflections",len(V)**2,"arms",sorted(lengths))
    return G


if __name__=="__main__":
    atlas()
    M,R=geometry()
    V=completed(M,R)
    verify(V[:72],[1,2,2])
    verify(V,[1,2,4])
    print("PASS")
