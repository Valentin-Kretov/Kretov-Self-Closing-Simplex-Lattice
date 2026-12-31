"""Odd ternary fields at rest, zero initial first moment and silent ports."""
from collections import Counter
from itertools import product
from math import comb
from verify_kscsl import X, R, N, C, lap, check

half = [i for i in range(C) if R[i] >= 2]
ports = [X.index(tuple(int(i==j) for j in range(3))) for i in range(3)]


def derivatives(y):
    # Odd spatial parity keeps both the center and oscillator zero.
    # Series products use raw even derivatives at zero velocity.
    rows, sq, cube = [y], [], []
    def mul(b,c,n,i):
        return sum(comb(2*n,2*j)*b[j][i]*c[n-j][i] for j in range(n+1))
    for n in range(4):
        sq.append([mul(rows,rows,n,i) for i in range(27)])
        cube.append([mul(sq,rows,n,i) for i in range(27)])
        rows.append([-l-rows[n][i]+4*cube[n][i]-3*mul(sq,cube,n,i)
                     for i,l in enumerate(lap(rows[n]))])
    return rows


def main():
    check(len(half)==10)
    read, outcome = Counter(), Counter()
    for word in product((-1,0,1), repeat=len(half)):
        if any(sum(X[i][k]*a for i,a in zip(half,word)) for k in range(3)):
            continue
        y = [0]*27
        for i,a in zip(half,word):
            y[i],y[26-i]=a,-a
        acc = tuple(sum(y[j] for j in N[p]) for p in ports)
        read[tuple(sorted(map(abs,acc)))]+=1
        axes = [k for k,a in enumerate(acc) if a]
        if not axes:
            for layer,lam in [(2,4),(3,3)]:
                f=[u if r==layer else 0 for u,r in zip(y,R)]
                check(lap(f)==[lam*u for u in f])
        if len(axes)!=1:
            continue
        k, = axes
        rot = [X.index(tuple(a if j==k else -a for j,a in enumerate(x))) for x in X]
        fixed = all(y[i]==y[j] for i,j in enumerate(rot))
        rows = derivatives(y)
        check(tuple(rows[1][p] for p in ports)==acc)
        first = next((2*n for n,row in enumerate(rows)
                      if any(row[p] for j,p in enumerate(ports) if j!=k)),None)
        check(fixed==(first is None))
        outcome[sum(map(abs,word)),abs(acc[k]),first]+=1
    check(read=={(0,0,0):45,(0,0,2):120,(0,0,4):6,(0,2,2):60,(2,2,2):24})
    check(outcome=={(4,2,None):24,(8,4,None):6,(5,2,6):48,(8,2,8):48})
    print("59049 fields |",sum(read.values()),"balanced |",read)
    print("126 axial starts (occupied pairs, acceleration, first transverse order)",outcome)


if __name__=="__main__":
    main()
