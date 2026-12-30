"""Exact tests for unit shell pulses at rest in the K-SCSL phi^6 cell."""
from fractions import Fraction as F
from itertools import product, permutations
from collections import Counter
from verify_kscsl import X, N, C, check, edges, dot
from verify_port_rays import force
from verify_triple_moves import states, neighbors, layer


def moment(y):
    return tuple(sum(x[j]*u for x,u in zip(X,y)) for j in range(3))


def main():
    ops = [tuple(X.index(tuple(x[j]*s for j,s in zip(p,d))) for x in X)
           for p in permutations(range(3)) for d in product((-1,1), repeat=3)]
    H = {t: {g for g in ops if tuple(sorted(g[i] for i in t)) == t}
         for t in states}
    kinds = sorted(set(map(layer,states)))
    counts = Counter()
    for t in states:
        k = kinds.index(layer(t))
        y = [F(i in t) for i in range(27)] + [F(0)]
        a = force(y)
        check(sum((y[i]-y[j])**2 for i,j in edges) == (14,12,12)[k])
        check(a[C] == (2,1,0)[k] and a[-1] == 0)
        check(moment(a) == moment(y) == (0,0,0))
        # Central difference is exact for each component's acceleration
        # derivative after extrapolating its degree-four even error.
        def slope(h):
            plus = force([u+h*v for u,v in zip(y,a)])
            minus = force([u-h*v for u,v in zip(y,a)])
            return [(u-v)/(2*h) for u,v in zip(plus,minus)]
        j4 = [(15*u-6*v+w)/10 for u,v,w in zip(slope(1),slope(2),slope(3))]
        m = moment(j4)
        check(m == tuple(3*sum(len(N[i])*X[i][j] for i in t) for j in range(3)))
        check(dot(m,m) == (18,54,0)[k])
        check(len(H[t]) == (4,2,6)[k])
        if k == 2:
            check(all(moment([sum(g[i]==j for g in H[t]) for j in range(27)])
                      == (0,0,0) for i in range(27)))
        for u in neighbors(t):
            counts[k,kinds.index(layer(u)),H[t]<=H[u]] += 1
    check(sum(counts.values()) == 336 and counts[1,1,True] == 24)
    check(sum(n for (_,_,ok),n in counts.items() if ok) == 24)
    print("44 pulses | E: 7 6 6 | center: 2 1 0 | fourth moment derivative squared: 18 54 0")
    print("312 directed moves excluded | 24 B-to-B directions undecided")


if __name__ == '__main__':
    main()
