"""Enumerate the complete recurrent neutral sector via the bipartite identity."""
from verify_hidden import Graph, C, check, both, inv, words, support, dec, add
from itertools import product,combinations
from collections import Counter
import csv, sys
from pathlib import Path

def dist(a,b):
    return sum(abs(dec(x)-dec(y)) for x,y in zip(a,b))

def run(g):
    fixed=[]
    for a,b in product(g.candidates(C),repeat=2):
        if g.tick(a,b,"sum")== (a,b):
            fixed.append((a,b))
    check(len(fixed)==27)
    def mix(s,t):
        return tuple({p:(a if p in both(g.e) else b)[p] for p in g.nodes} for a,b in zip(s,t))
    def key(s):
        return tuple(g.word(f,g.nodes) for f in s)
    def separate(a):
        return g.word(g.step(a),g.p)
    seen=set()
    observations=Counter()
    for s,t in product(fixed,repeat=2):
        a,b=mix(s,t)
        r=mix(t,s)
        check(g.tick(a,b,"sum")==r and g.tick(*r,"sum")== (a,b))
        check(g.word(a,g.p)==C and g.word(r[0],g.p)==C)
        seen.add(key((a,b)))
        # Two passive samples of the private edge sums, before any split.
        x,z=separate(s[0]),separate(t[0])
        check((separate(a),separate(r[0]))==(x,z))
        # Also test a real split followed by two independent local updates.
        for f,word1,word2 in [(a,x,z),(b,inv(x),inv(z))]:
            f1=g.step(f)
            f2=g.step(f1)
            check(g.word(f1,g.p)==word1 and g.word(f2,g.p)==word2)
            check(g.step(f2)==f1)
        observations[x,z]+=1
    check(len(seen)==729)
    check(len(observations)==(729 if g.cube else 361))
    rows=[]
    for s,t in combinations(fixed,2):
        x,z=separate(s[0]),separate(t[0])
        a,b=mix(s,t)
        q,r=mix(t,s)
        rows.append((x,z,dist(x,z),g.word(a,g.v),g.word(a,g.e),g.word(q,g.v),g.word(q,g.e)))
    if g.cube:
        hist=Counter(row[2] for row in rows)
        check(hist=={1:54,2:99,3:104,4:66,5:24,6:4})
        check(len({frozenset(row[:2]) for row in rows})==351)
        print("Distance histogram:",dict(sorted(hist.items())))
    print("Graph",54 if g.cube else 50,"phases",len(seen),"two-cycles",len(rows),"ordered readings",len(observations))
    return rows

if __name__=="__main__":
    run(Graph(False))
    rows=run(Graph(True))
    if "--csv" in sys.argv:
        with Path("cycles.csv").open("x",encoding="utf-8",newline="") as file:
            table=csv.writer(file)
            table.writerow("y z distance VA0 EA0 VA1 EA1".split())
            table.writerows(rows)
    print("K-SCSL 02 CYCLES PASS")
