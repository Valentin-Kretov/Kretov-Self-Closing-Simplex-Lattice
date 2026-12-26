"""K-SCSL 01. Python 3.10+, standard library. Run with python verify_kscsl.py."""
from collections import Counter
from itertools import product, combinations
from math import comb, fsum, sqrt
from fractions import Fraction as F

def check(ok):
    if not ok:
        raise AssertionError("verification failed")

def dot(x, y):
    return sum(a*b for a,b in zip(x,y,strict=True))

def dist(x,y):
    return sum(abs(a-b) for a,b in zip(x,y,strict=True))

def norm2(x):
    return dot(x,x)

X=list(product((-1,0,1), repeat=3))
C=X.index((0,0,0))
R=[norm2(x) for x in X]
A=list(zip(*X))
edges=[(i,j) for i,j in combinations(range(27),2) if dist(X[i],X[j])==1]
N=[[j for j in range(27) if dist(x,X[j])==1] for x in X]
def lap(v):
    return [len(row)*v[i]-sum(v[j] for j in row) for i,row in enumerate(N)]

def geometry():
    for d in range(3,27):
        # d times the orthogonal projector, checked in integers
        rows=[tuple(d*(i==j)-1 for j in range(d)) for i in range(d)]
        check(all(sum(x)==0 for x in rows))
        check(all(dot(x,y)==d*x[j] for x in rows for j,y in enumerate(rows)))
    H=((1,1,-1,-1),(1,-1,1,-1),(1,-1,-1,1))
    check(all(dot(a,b)==4*(a==b) for a in H for b in H))
    Y=Counter(tuple(dot(r,w) for r in H) for w in product(range(4),repeat=4))
    check(Counter(Y.values())=={1:110,2:50,3:14,4:1})
    n=Counter()
    for x in X:
        y=tuple(2*i for i in x)
        inv=[dot(x,c) for c in zip(*H)]
        v=[(t-min(inv))//2 for t in inv]
        check(tuple(dot(r,v) for r in H)==y and min(v)==0)
        check(Y[y]==4-max(v))
        n[norm2(x)]+=Y[y]
    check(n=={0:4,1:18,2:24,3:16})
    print("4D register: 256 words, 175 images, 27 ternary addresses, preimages",dict(sorted(n.items())))
    check(all(sum(a)==0 and norm2(a)==18 for a in A))
    check(all(dot(a,b)==0 for a,b in combinations(A,2)))
    check(C==13 and all(x==tuple(-t for t in X[26-i]) for i,x in enumerate(X)))
    hist=Counter(dist(a,b) for a,b in combinations(X,2))
    check(hist=={1:54,2:99,3:104,4:66,5:24,6:4})
    print("26-simplex: orthogonal rows, kernel on zero-sum subspace = 23; pairs",dict(sorted(hist.items())))
    check(len(edges)==54 and len(N[C])==6)
    for i,r in enumerate(R):
        check(sum(R[j]==r-1 for j in N[i])==r)
        check(sum(R[j]==r+1 for j in N[i])==2*(3-r))
    check(all((R[i]-R[j])%2 for i,j in edges))

def rank(rows):
    pivots={}
    for row in rows:
        v=list(map(F,row))
        for i,k in enumerate(v):
            k=v[i]
            if not k:
                continue
            if i not in pivots:
                pivots[i]=[x/k for x in v]
                break
            v=[a-k*b for a,b in zip(v,pivots[i])]
    return len(pivots)

def observability():
    e=[int(i==C) for i in range(27)]
    rows=[e]
    for _ in range(3):
        rows.append(lap(rows[-1]))
    check([r[C] for r in rows]==[1,6,42,318])
    check(rank(rows)==4 and rank(rows+A)==7)
    check(rank([[1]*27]+A)==4)
    for v,p,q in [(A[0],True,False),([27*i-1 for i in e],False,True),
                  ([x*y for x,y,z in X],False,False)]:
        check(any(dot(r,v) for r in A)==p)
        check(any(dot(r,v) for r in rows)==q)
    for h,expected in [(F(0),4),(F(1,10),4),(F(1),2)]:
        block=[e]
        for _ in range(5):
            v=block[-1]
            block.append([(1-h)*l+h*(27*t-sum(v)) for l,t in zip(lap(v),v)])
        check(rank(block)==expected)
    print("Combined kernel = 20; central ranks for h=0, 1/10, 1: 4, 4, 2")

def modes():
    # The tensor eigenbasis is checked against the actual 27 by 27 graph.
    basis={0:(1,1,1),1:(-1,0,1),3:(1,-2,1)}
    eig=Counter()
    weights=Counter()
    vectors=[]
    for a,b,c in product(basis,repeat=3):
        v=[basis[a][x+1]*basis[b][y+1]*basis[c][z+1] for x,y,z in X]
        lam=a+b+c
        check(norm2(v)>0 and lap(v)==[lam*t for t in v])
        check(all(dot(v,u)==0 for u in vectors))
        vectors.append(v)
        eig[lam]+=1
        weights[lam]+=F(v[C]**2,norm2(v))
    check(eig=={0:1,1:3,2:3,3:4,4:6,5:3,6:3,7:3,9:1})
    check(all(lap(a)==list(a) for a in A))
    check(sum(weights.values())==1)
    check(all(27*weights[3*k]==comb(3,k)*2**k==R.count(k) for k in range(4)))
    print("L spectrum",dict(sorted(eig.items())))
    print("Central weights",{k:str(v) for k,v in sorted(weights.items()) if v})
    # Independent construction via polynomials in the Laplacian.
    e=[int(i==C) for i in range(27)]
    v=e
    for p in range(11):
        check(v[C]==sum(w*k**p for k,w in weights.items()))
        check(all(dot(a,v)==0 for a in A))
        check(all(len({v[i] for i,r in enumerate(R) if r==k})==1 for k in range(4)))
        v=lap(v)
    for lam in (0,3,6,9):
        e=[t-lam*s for t,s in zip(lap(e),e)]
    check(not any(e))
    print("Moments 0..10 and central annihilating polynomial verified")
    # Uniform weight h for each of the 297 extra edges.
    for h in (F(0),F(1,10),F(1)):
        for v in vectors:
            lv=lap(v)
            actual=[lv[i]+h*sum(v[i]-v[j] for j in range(27) if j!=i and j not in N[i]) for i in range(27)]
            check(actual==[(1-h)*lv[i]+h*(27*v[i]-sum(v)) for i in range(27)])

def dynamics():
    # Dimensionless a=c0=mu=1. Linear coupling +g*q*psi_C in the energy.
    g=0.2
    omega=2.0
    def force(x):
        q=x[-1]
        y=x[:-1]
        f=[-l-s*(s*s-1)*(3*s*s-1) for l,s in zip(lap(y),y)]
        f[C]-=g*q
        return f+[-omega**2*q-g*y[C]]
    def energy(x,v):
        q=x[-1]
        return 0.5*(fsum(s*s for s in v)+fsum((x[i]-x[j])**2 for i,j in edges)
                   +fsum(s*s*(s*s-1)**2 for s in x[:-1])+omega**2*q*q)+g*q*x[C]
    def run(steps,q):
        dt=8/steps
        x=[0.0]*27+[q]
        v=[0.0]*28
        f=force(x)
        initial=energy(x,v)
        drift=peak=0.0
        for _ in range(steps):
            b=[s+0.5*dt*h for s,h in zip(v,f)]
            x=[s+dt*h for s,h in zip(x,b)]
            f=force(x)
            v=[s+0.5*dt*h for s,h in zip(b,f)]
            peak=max(peak,abs(x[C]))
            drift=max(drift,abs(energy(x,v)-initial))
            check(all(abs(x[i]-x[R.index(r)])<1e-12 for i,r in enumerate(R)))
        return x,drift/(initial or 1),peak
    check(run(800,0.0)[2]==0)
    out=[run(n,0.5) for n in (800,1600,3200)]
    neg=run(3200,-0.5)
    check(max(abs(a+b) for a,b in zip(out[-1][0],neg[0]))<1e-12)
    for n,(x,drift,peak) in zip((800,1600,3200),out):
        print(f"dt={8/n:.4f}  C(8)={x[C]:.10f}  max|C|={peak:.9f}  max relative energy drift={drift:.4e}")
    check(0<out[-1][1]<1e-5 and out[-1][2]>0)
    check(all(3.8<a[1]/b[1]<4.2 for a,b in zip(out,out[1:])))
    print("Control q=0 and inversion q -> -q verified")

if __name__=="__main__":
    geometry()
    modes()
    observability()
    dynamics()
    print("K-SCSL 01 PASS")
