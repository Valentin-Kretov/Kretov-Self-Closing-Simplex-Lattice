"""Orbits and local field histories in the balanced odd sector."""
from itertools import permutations, product
from collections import Counter
from verify_free_axis import half, derivatives
from verify_kscsl import X,C,N,R,check

def trace(f,p=None):
    from fractions import Fraction as F
    from math import comb
    rows=[list(f)+[0],[int(i==p) for i in range(28)]]
    sq,cube=[],[]
    def mul(b,c,n,i):
        return sum(comb(n,j)*b[j][i]*c[n-j][i] for j in range(n+1))
    for n in range(18):
        sq.append([mul(rows,rows,n,i) for i in range(27)])
        cube.append([mul(sq,rows,n,i) for i in range(27)])
        z=rows[n]
        r=[sum(z[j] for j in N[i])-(1+len(N[i]))*z[i]
           +4*cube[n][i]-3*mul(sq,cube,n,i) for i in range(27)]
        r[C]-=F(1,5)*z[-1]
        rows.append(r+[-4*z[-1]-F(1,5)*z[C]])
    return rows

def main():
    ops=[tuple(X.index(tuple(x[j]*s for j,s in zip(p,d))) for x in X)
         for p in permutations(range(3)) for d in product((-1,1),repeat=3)]
    classes=Counter()
    free=set()
    for w in product((-1,0,1),repeat=10):
        if any(sum(X[i][k]*a for i,a in zip(half,w)) for k in range(3)):
            continue
        y=[0]*27
        for i,a in zip(half,w):
            y[i],y[26-i]=a,-a
        h=sum(all(y[g[i]]==y[i] for i in range(27)) for g in ops)
        classes[h]+=1
        if h==1:
            free.add(tuple(y))
    check(classes=={1:48,2:120,3:32,4:24,6:16,8:12,24:2,48:1})
    f=min(free)
    check(free=={tuple(f[i] for i in g) for g in ops})
    print([X[i]for i in range(27) if f[i]==1])
    rows=derivatives(f)
    check(all(list(a[:27])==list(b) for a,b in zip(trace(f)[::2],rows)))
    S=[i for i in range(27) if i!=C]
    A=trace(f)
    B=[tuple(r[C]for r in trace(f,i))for i in S]
    local=[len({tuple(r[i] for r in A[:n]) for i in S}) for n in range(1,21)]
    central=[len({b[:n] for b in B}) for n in range(1,21)]
    check(local.index(26)==14 and central.index(26)==18)
    check(all(r[C]==0 for r in A))
    check(all(all(u==(-1)**(n+1)*v for n,(u,v) in enumerate(zip(b,c)))
              for b,c in zip(B,reversed(B))))
    check(len({b[1:16:2] for b in B})==13 and len({b[1:15:2] for b in B})<13)
    for i,b in zip(S[:13],B):
        first=next(n for n in range(0,19,2) if b[n])
        print(X[i],b[9],b[11],b[15],first,b[first])
    print(local,central)
    print([len({b[1:n:2] for b in B}) for n in range(1,21)])

if __name__=='__main__':
    main()
