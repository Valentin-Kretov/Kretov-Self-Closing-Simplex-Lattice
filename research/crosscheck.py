"""Optional comparison with an existing checkout of Kretov Matrix 3.0."""
import sys
from pathlib import Path
from itertools import product
from verify_hidden import Graph, C, check, words, add, read
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
import verify_shared_intersections as base
import verify_directed_junction as d
from ternary import engine

for a,b in product(words(4),repeat=2):
    check(add(a,b)==engine.add(a,b))
g=Graph(False)
names=dict(zip(g.v+g.e+g.p,d.vertices+d.edges+d.ports))
from verify_hidden import inv
names.update({inv(i):d.cell.opposite[j] for i,j in names.items()})
names[C]=d.CENTER
for u in g.nodes:
    check({names[v] for v in g.n[u]}==d.cell.adjacency[names[u]])
ref=set()
for w,L in base.candidates().items():
    for (a,h),(b,k) in product(L,repeat=2):
        if tuple(base.response(engine.add(i,j)) for i,j in zip(h,k))==w:
            ref.add(tuple("".join(f[names[v]] for v in g.nodes) for f in (a,b)))
seen=set()
for w in words(3):
    for a,b in product(g.candidates(w),repeat=2):
        if g.tick(a,b,"sum")!=(a,b):continue
        seen.add((g.word(a,g.nodes),g.word(b,g.nodes)))
        if w==C:
            for rule,mode in zip(("sum","one","minus","flip"),d.modes):
                t=((g.word(a,g.e),g.word(b,g.e)),(g.word(a,g.v),g.word(b,g.v),w))
                t0,orb=d.trace(t,mode)
                check(len(orb)==1)
                log=[]
                for _ in range(t0+1):
                    log.append(t[1][-1])
                    t=d.tick(t,mode)
                check(log==g.trace(a,b,rule))
check(seen==ref and len(ref)==837)
print("PASS: 6561 sums, 27 adjacency lists, 837 labelled fixed states, 108 port traces")
