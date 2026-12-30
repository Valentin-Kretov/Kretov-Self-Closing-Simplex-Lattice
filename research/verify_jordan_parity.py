"""Parity obstruction for a pointwise fixed Jordan frame. Standard library."""
from itertools import product
from math import sqrt
from verify_kscsl import X,C
from verify_koide_flow import require,project,delta


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def unit(v):
    return [x/sqrt(dot(v,v)) for x in v]


def frame(seeds, parity, anti):
    rows = list(seeds)
    for i,j in enumerate(anti):
        if i >= j:
            continue
        v = [float((k==i)+parity*(k==j)) for k in range(27)]
        for row in rows:
            a = dot(row,v)
            v = [x-a*y for x,y in zip(v,row)]
        if dot(v,v)>1e-14:
            rows.append(unit(v))
    return rows


def coordinates(anti,xyz):
    # Orthonormal coefficients of an Albert matrix in the trace metric.
    # Diagonal entries first, then 3 off-diagonal octonions times sqrt(2).
    e = delta(C)
    a = unit([y*y+z*z-2*x*x for x,y,z in X])
    b = unit([y*y-z*z for x,y,z in X])
    bright = unit(xyz)
    even = frame([e,a,b],1,anti)[3:]
    odd = frame([bright],-1,anti)[1:]
    require(len(even)==11 and len(odd)==12, "complements")
    even = [bright]+even
    rows = [[x/sqrt(3)+c*y+d*z for x,y,z in zip(e,a,b)] for c,d in
            ((2/sqrt(6),0),(-1/sqrt(6),1/sqrt(2)),(-1/sqrt(6),-1/sqrt(2)))]
    for i in (0,4,8):
        rows.extend(even[i:i+4]+odd[i:i+4])
    require(max(abs(dot(x,y)-int(i==j)) for i,x in enumerate(rows)
                for j,y in enumerate(rows))<1e-12, "trace isometry")
    for row,sign in zip(rows,[1]*3+([1]*4+[-1]*4)*3,strict=True):
        # A' = A + 2 |xyz><xyz| with normalized xyz.
        v = [row[i]+2*dot(row,bright)*z for i,z in zip(anti,bright)]
        require(max(abs(x-sign*y) for x,y in zip(v,row))<1e-12, "modified parity")
    return rows


def main():
    anti = [X.index(tuple(-v for v in x)) for x in X]
    odd = sum(i<j for i,j in enumerate(anti))
    require(odd == 13 and anti[C] == C, "lattice parity")
    s = project(delta(C))
    require(s[C]**2 < sum(t*t for t in s), "central vectors are independent")
    triples = set()
    for dims in product(range(9),repeat=3):
        valid = True
        for i,k in enumerate(dims):
            left,right = dims[i-1],dims[i-2]
            # Multiplication by any nonzero even element preserves parity.
            # Multiplication by any nonzero odd element exchanges it.
            if (k<8 and left!=right) or (k>0 and left+right!=8):
                valid = False
        if valid:
            triples.add(dims)
    require(triples == {(0,0,0),(4,4,4),(0,8,8),(8,0,8),(8,8,0)}, "Peirce counts")
    require(odd not in {sum(v) for v in triples}, "no 13-dimensional odd sector")
    # Explicit octonion example for the 12-dimensional case: Cayley-Dickson
    # grading on each copy. Basis products have index i xor j up to sign.
    sign = [1]*4+[-1]*4
    require(all(sign[i^j] == sign[i]*sign[j] for i,j in product(range(8),repeat=2)),
            "quaternion grading")
    xyz = [a*b*c for a,b,c in X]
    require(project(xyz)==xyz and all(xyz[i]==-xyz[j] for i,j in enumerate(anti)),
            "odd cubic mode")
    rows = coordinates(anti,xyz)
    require(max(abs(row[C]-(1/sqrt(3) if i<3 else 0)) for i,row in enumerate(rows))
            <1e-12, "central unit")
    print("Fixed-frame parity | Gamma27:",odd,"| Albert candidates:",
          sorted({sum(t) for t in triples}))


if __name__ == "__main__":
    main()
