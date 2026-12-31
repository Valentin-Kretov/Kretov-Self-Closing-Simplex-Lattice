"""Balanced corner backgrounds and hidden edge triples, no initial velocities."""
from itertools import product
from math import comb
from fractions import Fraction as F
from collections import Counter
from verify_kscsl import X,R,C,N,check
from verify_diaphragm import states,layer,ports


def signals(t,f):
    rows=[[int(i in t)+f[i] for i in range(27)]+[0]]
    sq,cube=[],[]
    def mul(b,c,n,i):
        return sum(comb(2*n,2*j)*b[j][i]*c[n-j][i] for j in range(n+1))
    for n in range(5):
        sq.append([mul(rows,rows,n,i) for i in range(27)])
        cube.append([mul(sq,rows,n,i) for i in range(27)])
        z=rows[n]
        r=[sum(z[j] for j in N[i])-(1+len(N[i]))*z[i]
           +4*cube[n][i]-3*mul(sq,cube,n,i) for i in range(27)]
        r[C]-=F(1,5)*z[-1]
        rows.append(r+[-4*z[-1]-F(1,5)*z[C]])
    return tuple(tuple(r[p] for p in ports) for r in rows)


def main():
    hidden=sorted(t for t in states if layer(t)==(2,2,2))
    K=[i for i in range(27) if R[i]==3]
    counts=Counter()
    for w in product((-1,0,1),repeat=8):
        if sum(w) or any(sum(a*X[i][j] for i,a in zip(K,w)) for j in range(3)):
            continue
        f=dict.fromkeys(range(27),0)
        f.update(zip(K,w))
        histories=[signals(t,f) for t in hidden]
        sizes=tuple(len({h[:n] for h in histories}) for n in range(2,7))
        counts[sizes]+=1
    check(counts=={(1,1,8,8,8):12,(1,1,4,8,8):12,(1,1,4,4,4):6,(1,1,1,1,4):2,(1,1,1,1,1):1})
    print(counts)


if __name__=='__main__':
    main()
