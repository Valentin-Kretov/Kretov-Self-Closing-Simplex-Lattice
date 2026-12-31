"""Observability of equal shell pulses for the K-SCSL cell."""
from fractions import Fraction as F
from itertools import product, permutations, combinations
from collections import Counter
from verify_kscsl import X, R, C, check
from verify_triple_moves import states, layer
from verify_port_rays import force

ports = [i for i in range(27) if R[i] == 1]
pairs = [i for i in range(13) if R[i] == 2]


def sign(x):
    return int(x > 0) - int(x < 0)


def edge(t, i):
    return int(i in t) - int(26-i in t)


def main():
    ops = [tuple(X.index(tuple(x[j]*s for j,s in zip(p,d))) for x in X)
           for p in permutations(range(3)) for d in product((-1,1), repeat=3)]
    def act(t,g):
        return tuple(sorted(g[i] for i in t))

    hidden = {t for t in states if layer(t) == (2,2,2)}
    for t in states:
        check({act(t,g) for g in ops} == {u for u in states if layer(u)==layer(t)})
    for t in hidden:
        H = [g for g in ops if act(t,g)==t]
        check({g[ports[0]] for g in H} == set(ports))
        for i in pairs:
            if edge(t,i)==0:
                check(any(g[i]==26-i for g in H))
    # For equal oriented codes a single symmetry maps the entire respective
    # pair traces, preserving the order of the endpoints for each probe.
    for i in pairs:
        for t,u in product(hidden,repeat=2):
            if edge(t,i)==edge(u,i):
                check(any(g[i]==i and act(t,g)==u for g in ops))

    def codes(t,S):
        return tuple(edge(t,i) for i in S)
    good = [[S for S in combinations(pairs,m)
             if len({codes(t,S) for t in hidden})==8] for m in (1,2,3)]
    check(list(map(len,good))==[0,0,16])
    S = tuple(X.index(x) for x in [(-1,-1,0),(-1,0,-1),(-1,0,1)])
    check(S in good[2])
    for a in (F(1,3),F(1),F(3)):
        words = {}
        for t in states:
            y = [a*(i in t) for i in range(27)]+[F(0)]
            acc = force(y)
            w = tuple(sign(acc[i]) for i in ports)
            check(acc[C]==a*w.count(-1))
            words[t] = w
        check(Counter(Counter(words.values()).values())=={1:36,8:1})
        check({t for t in states if words[t]==(1,)*6}==hidden)
        check(len({(words[t],codes(t,S)) for t in states})==44)
    print("Center 3 | ports 37 | extended 44 | separating triples 16/20")


if __name__ == '__main__':
    main()
