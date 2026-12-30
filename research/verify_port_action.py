"""Exact variation of Gamma27 spring energies, Python 3.10+."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from verify_kscsl import X, N, C, R, edges


def require(ok, label):
    if not ok:
        raise ValueError(label)


def stiffness(weights):
    # Hessian of sum w_ij (psi_i - psi_j)^2 / 2 on shell amplitudes.
    k = [[F(0) for _ in range(3)] for _ in range(3)]
    for (i, j), w in weights.items():
        b = [int(R[i] == r) - int(R[j] == r) for r in (1, 2, 3)]
        for a, d in product(range(3), repeat=2):
            k[a][d] += w*b[a]*b[d]
    return k


def det(m):
    (a,b,c),(d,e,f),(g,h,i) = m
    return a*(e*i-f*h) - b*(d*i-f*g) + c*(d*h-e*g)


def lap(v):
    return [sum(v[i]-v[j] for j in row) for i,row in enumerate(N)]


def link(i, j):
    return min(i,j), max(i,j)


def main():
    mass = [R.count(i) for i in (1,2,3)]
    require(mass == [6,12,8], "shell mass")
    full = Counter(edges)
    require(len(full) == 54 and set(full.values()) == {1}, "open cell")
    require(stiffness(full) == [[30,-24,0],[-24,48,-24],[0,-24,24]], "raw Hessian")
    total = Counter()
    for p in N[C]:
        sides = set(N[p]) - {C}
        ends = {e: {u for u in N[e] if R[u] == 3} for e in sides}
        covers = [pair for pair in combinations(sorted(sides),2)
                  if len(ends[pair[0]] | ends[pair[1]]) == 4]
        require(len(covers) == 2, "square matchings")
        avg = Counter()
        for pair in covers:
            selected = Counter([link(C,p)] + [link(p,e) for e in pair] +
                               [link(e,u) for e in pair for u in ends[e]])
            require(selected <= full and len(selected) == 7, "selected bonds")
            for edge in selected:
                avg[edge] += F(1, len(covers))
        total.update(avg)
        k = stiffness(avg)
        require(k == [[3,-2,0],[-2,6,-4],[0,-4,4]], "port form")
        # Characteristic polynomial of G^-1 K. Four samples determine a cubic.
        for x in map(F, range(4)):
            h = [[k[i][j]/mass[i] - x*(i == j) for j in range(3)] for i in range(3)]
            y = F(1,2) - x
            require(det(h) == y*(y*y-F(2,9)), "port spectrum")

    # Identity of edge weights, valid even away from shell-constant fields.
    missing = Counter({(i,j):F(1,2) for i,j in full if {R[i],R[j]} == {1,2}})
    require(len(missing) == 24 and total + missing == full, "energy partition")
    require(stiffness(missing) == [[12,-12,0],[-12,12,0],[0,0,0]], "residual")
    # Equal stiffness per site and fixed center link. Check uniqueness.
    require(det([[1,0,-mass[0]],[1,1,-mass[1]],[0,1,-mass[2]]]) != 0,
            "unique balanced form")
    # P_3 delta_C via interpolation on the full integer spectrum.
    v = [F(i == C) for i in range(len(X))]
    for mu in (0,1,2,4,5,6,7,9):
        v = [(a-mu*b)/(3-mu) for a,b in zip(lap(v),v)]
    require(v == [F(2-r,9) for r in R] and v[C] == F(2,9), "projector")
    require(lap(v) == [3*x for x in v] and sum(x*x for x in v) == v[C], "norm")
    print("PASS | 6 ports | 54 bond identity | unique balance | P3(C,C)=2/9")


if __name__ == "__main__":
    main()
