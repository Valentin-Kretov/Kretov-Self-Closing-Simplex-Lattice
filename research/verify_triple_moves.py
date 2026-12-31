"""Exact shell exchange checks. Run from the K-SCSL root with Python 3.10+."""
from collections import Counter
from itertools import combinations, permutations
from verify_kscsl import X, N, C, R, check

shell = set(range(len(X))) - {C}
states = {t for t in combinations(sorted(shell), 3)
          if all(sum(col) == 0 for col in zip(*(X[i] for i in t)))}


def neighbors(t):
    # A pair of elementary steps, leaving the third address fixed.
    for i, j in combinations(t, 2):
        k, = set(t) - {i, j}
        for u in N[i]:
            for v in N[j]:
                s = tuple(sorted((u, v, k)))
                if s in states and s != t:
                    yield s


def layer(t):
    return tuple(sorted(R[i] for i in t))


def main():
    graph = {t: set(neighbors(t)) for t in states}
    kinds = sorted(set(map(layer, states)))
    check(len(states) == 44 and kinds == [(1,1,2), (1,2,3), (2,2,2)])
    rows = ((2,4,2), (2,3,2), (3,6,0))
    sizes = ((9,34,44), (8,29,44), (10,31,44))
    for t, adj in graph.items():
        check(len(adj) == len(list(neighbors(t))))
        check(all(t in graph[s] for s in adj))
        # Independent characterization by minimum total displacement.
        for s in states:
            d = min(sum(abs(a-b) for i,j in zip(t,p)
                        for a,b in zip(X[i],X[j])) for p in permutations(s))
            check((d == 2) == (s in adj))
        h = kinds.index(layer(t))
        counts = Counter(map(layer, adj))
        check(tuple(counts[k] for k in kinds) == rows[h])
        seen = {t}
        for n in sizes[h]:
            seen |= {s for u in seen for s in graph[u]}
            check(len(seen) == n)

    # Unnormalized stationary counts at uniform times and at jump epochs.
    for mass, num, den in [({t: 1 for t in states}, 6, 11),
                           ({t: len(graph[t]) for t in states}, 1, 2)]:
        check(den * sum(mass[t] for t in states if layer(t) == kinds[1])
              == num * sum(mass.values()))
        for axis in range(3):
            i, j = (axis+1)%3, (axis+2)%3
            twice = 0
            for t, w in mass.items():
                x, y, _ = map(X.__getitem__, t)
                twice += w * (-1 if (x[i]*y[j]-x[j]*y[i])%3 else 2)
            check(twice * (11 if den == 11 else 14) == sum(mass.values()))
    check(sum(map(len, graph.values())) == 336)
    print("44 triples | 168 exchanges | diameter 3 | time 6/11 | jumps 1/2")


if __name__ == "__main__":
    main()
