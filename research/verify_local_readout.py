"""Local readout on the original Gamma27 links, with no change to the force."""
from itertools import combinations
from collections import Counter
from verify_kscsl import X, N, R, check
from verify_diaphragm import ports, states, layer

def channel(t,p):
    return tuple(i for i in N[p] if i in t)

def main():
    hidden = [t for t in states if layer(t)==(2,2,2)]
    def count(P):
        return len({tuple(channel(t,p) for p in P) for t in hidden})
    check(all(count([p])==4 for p in ports))
    counts = Counter()
    for p,q in combinations(ports,2):
        n = count([p,q])
        opposite = p+q==26
        counts[opposite,n]+=1
        if opposite:
            for t in hidden:
                i, = channel(t,p)
                j, = channel(t,q)
                k = X.index(tuple(-a-b for a,b in zip(X[i],X[j])))
                check(tuple(sorted((i,j,k)))==t)
        else:
            shared = [t for t in hidden if channel(t,p)==channel(t,q)]
            check(len(shared)==2)
    check(counts == {(False,7):12,(True,8):3})
    print(counts)
    # Independent inverse search over all pairings of signed ports.
    def match(P):
        if not P:
            yield ()
            return
        p,*tail=P
        for q in tail:
            for rest in match([r for r in tail if r!=q]):
                yield ((p,q),)+rest
    all_pairs=list(match(ports))
    valid=set()
    for M in all_pairs:
        if any(p+q==26 for p,q in M):
            continue
        nodes=[X.index(tuple(a+b for a,b in zip(X[p],X[q]))) for p,q in M]
        valid.add(tuple(sorted(nodes)))
    check(len(all_pairs)==15 and valid==set(hidden))
    print("15 pairings | 8 allowed | 3 opposite pairs recover every hidden pulse")

if __name__=="__main__":
    main()
