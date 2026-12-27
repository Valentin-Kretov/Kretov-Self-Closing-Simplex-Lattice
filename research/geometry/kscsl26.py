"""K-SCSL 26. Exact integer tests: python3 kscsl26.py. Requires NumPy."""
from collections import Counter
from itertools import product, combinations
from pathlib import Path
import csv
import numpy as np


def require(cond, label):
    if not cond:
        raise ArithmeticError(label)


def det(u, v):
    return u[0]*v[1]-u[1]*v[0]


def triple(a, b, c):
    return (a[2]*det(b,c)-b[2]*det(a,c)+c[2]*det(a,b))%3


def add(a, b):
    # Alternating coordinates z = old_z + x*y over F_3.
    return ((a[0]+b[0])%3, (a[1]+b[1])%3, (a[2]+b[2]-det(a,b))%3)


def scale(s, v):
    return tuple(s*x%3 for x in v)


def canon(v):
    return min(v,scale(-1,v))


Z=(0,0,1)
D=((1,0),(0,1),(1,1),(1,2))
X=list(product(range(3),repeat=3))
P=[Z]+[v+(h,) for v in D for h in range(3)]
E=np.eye(27,dtype=np.int64)
O=E*0
J=O+1


def layer(u):
    return D.index(u[:2])


def matrix(frame,twisted=True):
    moves=[scale(s,a) for a in frame for s in (1,2)]
    def translate(x,d):
        if twisted:
            return add(x,d)
        return tuple((a+b)%3 for a,b in zip(x,d))
    A=O.copy()
    for i,x in enumerate(X):
        A[i,[X.index(translate(x,d)) for d in moves]]=1
    require(np.array_equal(A,A.T) and (A.sum(1)==6).all(),"graph")
    return A


def test_frame(frame):
    ind=bool(triple(*frame))
    dirs=tuple(sorted({layer(x) for x in frame if x!=Z}))
    A=matrix(frame)
    A2=A@A%3
    A3=A2@A%3
    A4=A2@A2%3
    A5=A4@A%3
    require(not A5.any(),"A^5")
    require(np.array_equal(A4,J if len(dirs)==2 else O),"focusing law")
    B=matrix(frame,False)
    require(not ((B@B@B)%3).any(),"commutative control")
    M=np.block([[2*E+A,-E],[E,O]])%3
    Id=np.eye(54,dtype=np.int64)
    M3=M@M@M%3
    M9=M3@M3@M3%3
    M27=M9@M9@M9%3
    require(np.array_equal(M27,Id),"T^27")
    require(np.array_equal(M9,(Id+np.block([[A4,-A4],[A4,-A4]]))%3),"T^9")
    p=next(d for d,m in [(1,M),(3,M3),(9,M9),(27,M27)] if np.array_equal(m,Id))
    nil=next(i for i,v in enumerate([A,A2,A3,A4,A5],1) if not v.any())
    require(nil=={1:2,2:5,3:3}[len(dirs)],"nilpotency")
    require(p==(27 if len(dirs)==2 else 9),"period")

    return ind,dirs,nil,p


def readout():
    # Intrinsic grouping of the frames. No root coordinates are used here.
    hist=Counter()
    for f in combinations(P,3):
        ind,dirs,nil,p=test_frame(f)
        hist[(ind,len(dirs),Z in f,nil,p)]+=1
        yield f,ind,dirs,nil,p
    for k,v in sorted(hist.items()):
        print('ind, directions, contains Z, nil, period:',k,'count',v)


# Vectors scaled by 3. Ternary tetracode: words (a,b,a+b,a-b).
U=3*np.eye(3,dtype=np.int64)-1
def word(a,b):
    return (a%3,b%3,(a+b)%3,(a-b)%3)


def root_a2(block,i,sign=1):
    r=np.zeros((4,3),dtype=np.int64)
    r[block]=sign*(U[i]-U[(i+1)%3])
    return tuple(r.ravel())


def mixed(code,indices):
    r=np.zeros((4,3),dtype=np.int64)
    seq=iter(indices)
    for j,c in enumerate(code):
        if c:
            r[j]=(1 if c==1 else -1)*U[next(seq)]
    return tuple(r.ravel())


def e6_label(f,dirs):
    # Convention: missing direction 0 labels three A2's, others label
    # triples according to the sum of indices mod 3.
    j=next(iter(set(range(4))-set(dirs)))
    h=triple(*f)
    i,k=(h*f[0][2])%3,(h*f[1][2])%3
    if j==0:
        return root_a2(i,k,1 if h==1 else -1)
    return mixed(word(h,h),(i,k,(j-1-i-k)%3))


def mixed_label(f,dirs):
    # Classify by which of Z, first or second direction is doubled.
    a,b=dirs
    A=[v[2] for v in f if v!=Z and layer(v)==a]
    B=[v[2] for v in f if v!=Z and layer(v)==b]
    cat=0 if Z in f else (1 if len(A)==2 else 2)
    def single_or_missing(v):
        return v[0] if len(v)==1 else next(iter(set(range(3))-set(v)))
    digits=(cat,single_or_missing(A),single_or_missing(B))
    return mixed(CODES[dirs],digits)


pairs=list(combinations(range(4),2))
CODES=dict(zip(pairs,[word(a,b) for a,b in product(range(3),repeat=2) if a!=b]))


def simple_basis(R, gram):
    # Choose the lexicographically positive half, then indecomposables.
    positive=[i for i,r in enumerate(R) if next(k for k in r if k)>0]
    sums={tuple(R[i]+R[j]) for i,j in combinations(positive,2)}
    ids=[i for i in positive if tuple(R[i]) not in sums]
    sub=gram[np.ix_(ids,ids)]
    require(len(ids) in (2,6,8),"basis length")
    H=2*np.eye(len(ids),dtype=int)-sub
    require(((H==0)|(H==1)).all(),"Dynkin edges")
    if len(ids)==2:
        require(H.sum()==2,"A2 edge")
        return
    hub,=np.flatnonzero(H.sum(1)==3)
    arms=[]
    for i in np.flatnonzero(H[hub]):
        seen={hub}
        todo=[i]
        while todo:
            j=todo.pop()
            if j not in seen:
                seen.add(j)
                todo.extend(np.flatnonzero(H[j]))
        arms.append(len(seen)-1)
    require(sorted(arms)=={6:[1,2,2],8:[1,2,4]}[len(ids)],"Dynkin tree")
    print("simple indices (0-based):",ids,"arms",sorted(arms))

def verify_roots(roots,rank):
    R=np.array(roots,dtype=np.int64)
    require(len(set(roots))==len(R),"injectivity")
    gram=R@R.T
    require((gram%9==0).all(),"integral products")
    gram//=9
    require((gram.diagonal()==2).all(),"squared lengths")
    require(np.array_equal(gram@gram,(2*len(R)//rank)*gram),"rank certificate")
    simple_basis(R,gram)
    pool=set(roots)
    for i,r in enumerate(R):
        reflected=R-gram[:,i,None]*r
        require(all(tuple(s) in pool for s in reflected),"reflection closure")
    connected={0}
    while True:
        new=connected|set(np.flatnonzero((gram[list(connected)]!=0).any(axis=0)))
        if new==connected:
            break
        connected=new
    require(len(connected)==len(R),"irreducibility")
    print("roots",len(R),"rank",rank,"reflections",len(R)**2,"PASS")
    return gram


def audit_symmetries(rows):
    # All maps (u,z) -> (M u, det(M) z + l(u)), u in F3^2
    perms=[]
    normalize={canon(p):i for i,p in enumerate(P)}
    for a,b,c,d,i,j in product(range(3),repeat=6):
        w=(a*d-b*c)%3
        if w==0:
            continue
        def image(p):
            x,y,z=p
            return normalize[canon(((a*x+b*y)%3,(c*x+d*y)%3,(w*z+i*x+j*y)%3))]
        perms.append(tuple(map(image,P)))
    require(len(set(perms))==432,"group size")
    def act(g,f):
        return tuple(sorted(g[x] for x in f))
    F=[tuple(map(P.index,f)) for f,ind,d,n,p in rows if ind and len(d)==3]
    start=F[0]
    H=[g for g in perms if act(g,start)==start]
    orb={act(g,start) for g in perms}
    require(orb==set(F) and len(H)==6,"orbit stabilizer")
    fix=[f for f in F if all(act(g,f)==f for g in H)]
    require(len(fix)==3,"centralizer")
    print("432 symmetries; orbit",len(orb),"stabilizer",len(H),"fixed triples",fix)
    for target in fix:
        equiv={act(g,start):act(g,target) for g in perms}
        require(len(set(equiv.values()))==72,"equivariant permutation")
        require(all(equiv[act(g,start)]==act(g,target) for g in perms),"well defined")
        require(all(equiv[equiv[equiv[f]]]==f for f in F),"cube identity")
    code={word(a,b) for a,b in product(range(3),repeat=2)}
    require({tuple((a*x+b*y)%3 for x,y in D) for a,b in product(range(3),repeat=2)}==code,"code")
    require(all(sum(x*y for x,y in zip(u,v))%3==0 for u,v in product(code,repeat=2)),"dual")
    print("shears = tetracode, weights",Counter(sum(x!=0 for x in v) for v in code))
    heights=list(product(range(3),repeat=4))
    triple_counts=Counter()
    for q in heights:
        lifts=[p+(z,) for p,z in zip(D,q)]
        n=sum(not triple(*f) for f in combinations(lifts,3))
        require(n==(4 if q in code else 1),"dependent faces")
        triple_counts[n]+=1
    print("dependent faces per choice of four lifts:",triple_counts)
    return F

def main():
    require(len(set(map(canon,P)))==13,"axes")
    for x,y,z in product(X,repeat=3):
        require(add(add(x,y),z)==add(x,add(y,z)),"group")
    lines={tuple(sorted(add(x,scale(t,d)) for t in range(3))) for x in X for d in P}
    affine={tuple(sorted(tuple((u+t*v)%3 for u,v in zip(x,d)) for t in range(3))) for x in X for d in P}
    require(lines==affine and len(lines)==117,"same affine lines")
    rows=list(readout())
    audit_symmetries(rows)
    f2=[f for f,ind,d,n,p in rows if ind and len(d)==2]
    e6=[e6_label(f,d) for f,ind,d,n,p in rows if ind and len(d)==3]
    mix=[mixed_label(f,d) for f,ind,d,n,p in rows if ind and len(d)==2]
    require(len(f2)==162 and len(e6)==72 and len(rows)==286,"partition")
    ext=[root_a2(3,i,s) for i in range(3) for s in (1,-1)]
    roots=e6+ext+mix
    reference={root_a2(k,i,s) for k,i,s in product(range(4),range(3),(1,-1))}
    reference.update(mixed(word(a,b),i) for a,b in product(range(3),repeat=2)
                     if a or b for i in product(range(3),repeat=3))
    require(reference==set(roots),"independent tetracode catalogue")
    verify_roots(e6,6)
    verify_roots(ext,2)
    G=verify_roots(roots,8)
    require(not G[:72,72:78].any(),"orthogonality")
    print("mixed layers by last block",sorted(Counter(r[9:] for r in mix).values()))
    frames=[f for f,ind,d,n,p in rows if ind and len(d)==3]
    for f,r in zip(frames,e6):
        neg=tuple((x,y,-z%3) for x,y,z in f)
        require(e6_label(neg,tuple(map(layer,f)))==tuple(-a for a in r),"opposite")
    print("fixed horizontal plane, 72/72 opposites match")
    def shear(f):
        return tuple((x,y,(z+x)%3) for x,y,z in f)
    W=np.array([e6_label(shear(f),tuple(map(layer,f))) for f in frames])
    mismatch=np.count_nonzero(W@W.T!=np.array(e6)@np.array(e6).T)//2
    require(mismatch>0,"shear diagnostic")
    print("chosen E6 labeling: Gram mismatches under z -> z+x",mismatch,"of 2556 unordered pairs")
    def fmt(xs):
        return ' '.join(map(str,xs))
    with Path(__file__).with_name('frames.csv').open('w',encoding='utf-8',newline='') as out:
        w=csv.writer(out)
        w.writerow(['axis_1','axis_2','axis_3','independent','directions','central_axis','nil_index','period','class','root_times_3'])
        for f,ind,d,n,p in rows:
            cls,r=('dependent',()) if not ind else (('E6',e6_label(f,d)) if len(d)==3 else ('mixed',mixed_label(f,d)))
            w.writerow([*map(fmt,f),int(ind),fmt(d),int(Z in f),n,p,cls,fmt(r)])
        for r in ext:
            w.writerow(['']*8+['added_A2',fmt(r)])
    print("PASS")

if __name__=='__main__':
    main()
