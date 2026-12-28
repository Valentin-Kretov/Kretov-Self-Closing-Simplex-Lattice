"""K-SCSL §§48–51. Exact finite registers and the common-mode transport.
Run from the root with python3 -B research/axis.py [--csv PATH].
"""
from argparse import ArgumentParser
from collections import Counter
import csv
from fractions import Fraction
from itertools import product, combinations
from pathlib import Path

H = ((1,1,-1,-1), (1,-1,1,-1), (1,-1,-1,1))
U = (1,1,1,1)
E = tuple(zip(*((U,)+H)))
GRID = set(product((-1,0,1), repeat=3))


def require(ok, label):
    if not ok:
        raise AssertionError(label)


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def mul(p,q):
    a,b,c,d = p
    w,x,y,z = q
    return (a*w-b*x-c*y-d*z, a*x+b*w+c*z-d*y,
            a*y-b*z+c*w+d*x, a*z+b*y-c*x+d*w)


def neg(q):
    return tuple(-x for x in q)


def raw(q):
    return tuple(dot(row,q) for row in H)


def bal(x):
    return (x+1)%3-1


def read(q):
    return tuple(map(bal,raw(q)))


def weight(q):
    return sum(x!=0 for x in q)


def finite():
    basis = tuple(tuple(int(j==i) for j in range(4)) for i in range(4))
    group = set(basis) | set(map(neg,basis))
    one,i,j,k = basis
    require(mul(i,j)==k and mul(j,i)==neg(k), 'orientation')
    for a,b,c in product(group,repeat=3):
        require(mul(a,b) in group and mul(mul(a,b),c)==mul(a,mul(b,c)), 'Q8')
    positive = {tuple(int(j in subset) for j in range(4))
                for n in range(1,5) for subset in combinations(range(4),n)}
    seeds = positive | set(map(neg,positive))
    require(Counter(map(weight,seeds))=={1:8,2:12,3:8,4:2}, 'simplex faces')
    require(len(set(map(read,seeds)))==15, 'initial addresses')
    states = {mul(q,g) for q,g in product(seeds,group)}
    require(Counter(map(weight,states))=={1:8,2:24,3:32,4:8}, 'closure')
    require(all(len({mul(q,g) for g in group})==8 for q in states), 'free action')
    for q,g in product(states,group):
        p = mul(q,g)
        require(p in states and dot(p,p)==dot(q,q), 'action')
    missing = set(product((-1,0,1),repeat=4))-states
    require(missing=={(0,)*4}|{q for q in product((-1,1),repeat=4)
                             if q.count(-1)%2}, 'complement')
    require({q for q in states if read(q)==(0,0,0)}=={U,neg(U)}, 'center')
    fibers = Counter(map(read,states))
    require(set(fibers)==GRID and all(n==(2 if weight(x) in (0,3) else 3)
                                     for x,n in fibers.items()), 'all fibers')
    require({read(mul(q,i)) for q in (U,neg(U))}=={(0,0,-1),(0,0,1)}, 'ports')
    corners = set(map(raw,group))
    mids = Counter(tuple((a+b)//2 for a,b in zip(u,v)) for u,v in product(corners,repeat=2))
    require(set(mids)==GRID and all(n==2**(3-weight(x)) for x,n in mids.items()), 'midpoints')
    # The low trit of two successive readings recovers the full ternary word.
    for q in product((-1,0,1),repeat=4):
        x,y,z = read(q)
        y1,x1,s1 = read(mul(q,i))
        require((y1,x1)==(y,-x), 'quarter turn')
        require(tuple(bal(dot(col,(-s1,x,y,z))) for col in E)==q, 'inverse mod 3')
    # Separate register: real B=H/2. Store twice each measured coordinate.
    words = list(product(range(4),repeat=4))
    hist = Counter(map(raw,words))
    require(len(hist)==175 and sum(hist[tuple(2*t for t in x)] for x in GRID)==62,
            'real register')
    require(len({(raw(q),raw(mul(q,i))) for q in words})==256, 'two real readings')
    require(len(set(map(read,words)))==27, 'reduced register')
    print('Q8 PASS | 30 -> 72 -> 27 | 64 -> 27 | fibers 2,18,36,16')
    print('Inverse PASS | 81 ternary pairs of readings | 256 real pairs of readings')
    return seeds,states


def axis():
    # nP_n=nI-J.  Product of mean transports J_mn/n telescopes exactly.
    for n in range(3,28):
        for a,b in product(range(n),repeat=2):
            row = lambda j: tuple(n*int(j==t)-1 for t in range(n))
            require(dot(row(a),row(b))==n*row(a)[b] and sum(row(a))==0, 'projector')
    def transfer(v,m):
        return (sum(v)/len(v),)*m
    for n in range(3,28):
        v=tuple(map(Fraction,range(1,n+1)))
        z=tuple(a-b for a,b in zip(v,transfer(v,n)))
        for m in range(3,28):
            require(not any(transfer(z,m)), 'contrast')
            require(transfer(transfer(v,m),n)==transfer(v,n), 'round trip')
            for d in (3,4,8,11,26,27):
                require(transfer(transfer(v,m),d)==transfer(v,d), 'mean composition')
    for a,row in enumerate(H):
        require(sum(row)==0 and all(dot(row,b)==4*(a==j) for j,b in enumerate(H)), 'H')
    # Rows of the 26-simplex readout, including the scalar before centering.
    rows = [(1,)*27,*zip(*sorted(GRID))]
    for a,b in product(range(4), repeat=2):
        require(dot(rows[a],rows[b])==([27,18,18,18][a] if a==b else 0), 'lift')
    print('Common mode PASS | D=3..26 | 27 vertex channels | 23 hidden contrasts')


def export(path,seeds,states):
    with path.open('w',newline='',encoding='utf-8') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(('a','b','c','d','seed','sum','x','y','z','next_x','next_y','next_z'))
        for q in sorted(states):
            out.writerow((*q,int(q in seeds),sum(q),*read(q),*read(mul(q,(0,1,0,0)))))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--csv',type=Path)
    args=parser.parse_args()
    seeds,states=finite()
    axis()
    if args.csv:
        export(args.csv,seeds,states)
