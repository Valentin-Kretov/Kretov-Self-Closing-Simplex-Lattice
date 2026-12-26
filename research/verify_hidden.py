"""K-SCSL 02. Python 3.10+, standard library only. Exact balanced ternary fields."""
from functools import lru_cache, reduce
from itertools import product, combinations
from collections import Counter
import csv, sys
from pathlib import Path

T="-0+"
def check(ok):
    if not ok:
        raise AssertionError("verification failed")

def inv(s):
    return s.translate(str.maketrans("-+","+-"))

@lru_cache(None)
def add(a,b):
    # Direct balanced digit adder: normalize each step by successor/predecessor.
    out=[]
    carry="0"
    for i in range(1,max(len(a),len(b))+2):
        v=a[-i] if i<=len(a) else "0"
        t=b[-i] if i<=len(b) else "0"
        c="0"
        for delta in (() if t==inv(carry) else (t,carry)):
            if delta=="+":
                if v=="+": c,v="+","-"
                else: v={"-":"0","0":"+"}[v]
            if delta=="-":
                if v=="-": c,v="-","+"
                else: v={"+":"0","0":"-"}[v]
        out.append(v)
        carry=c
    return "".join(out[::-1]).lstrip("0") or "0"

def total(it):
    return reduce(add,it,"0")

def read(h):
    return inv(h[0])

def sgn_dot(p,y):
    return total("0" if "0" in (i,j) else "+" if i==j else "-" for i,j in zip(p,y))[0]

def words(k):
    return ["".join(w) for w in product(T,repeat=k)]

def opposite(v):
    return tuple(map(inv,v))

def support(y):
    return len(y)-y.count("0")

def dec(b):
    n=0
    for d in b:
        n=3*n+{"-":-1,"0":0,"+":1}[d]
    return n

# First four vertices are one tetrahedron. Pair order ab ac ad bc bd cd.
pairs=list(combinations(range(4),2))
P=("+00","0+0","00+")
V=("+++","+--","-+-","--+")
E=tuple(y for y in words(3) if support(y)==2 and y<inv(y))
C="000"
def both(group):
    return tuple(group)+tuple(map(inv,group))

class Graph:
    def __init__(self,cube):
        self.cube=cube
        self.v=V if cube else tuple("V+"+x for x in "abcd")
        self.e=E if cube else tuple("E+"+"abcd"[i]+"abcd"[j] for i,j in pairs)
        self.p=P if cube else ("X+ab","X+ac","X+ad")
        self.nodes=(C,)+both(self.v+self.e+self.p)
        self.n={x:[] for x in self.nodes}
        def join(a,b):
            self.n[a].append(b)
            self.n[b].append(a)
        if cube:
            for a,b in combinations(self.nodes,2):
                if sum(i!=j for i,j in zip(a,b))==1 and all(i==j or "0" in (i,j) for i,j in zip(a,b)):
                    join(a,b)
        else:
            for v in both(self.v): join(v,C)
            for x in both(self.p): join(x,C)
            for k,(i,j) in enumerate(pairs):
                x=self.p[k] if k<3 else inv(self.p[5-k])
                for s in (lambda x:x,inv):
                    join(s(self.e[k]),s(self.v[i]))
                    join(s(self.e[k]),s(self.v[j]))
                    join(s(self.e[k]),s(inv(x)))
        check(len(self.n)==27 and sum(map(len,self.n.values()))==(108 if cube else 100))
        check(all(set(map(inv,self.n[u]))==set(self.n[inv(u)]) for u in self.nodes))

    def local(self,f,u):
        return total(f[w] for w in self.n[u])

    def step(self,f):
        return {u:"0" if u==C else read(self.local(f,u)) for u in self.nodes}

    def word(self,f,sites):
        return "".join(f[u] for u in sites)

    def inputs(self,f):
        return tuple(self.local(f,p) for p in self.p)

    def candidates(self,w,balanced=True):
        # Vertices and ports fix every edge. Check the vertex equations.
        vs=both(self.v) if not balanced else self.v
        for v in words(len(vs)):
            f={C:"0",**dict(zip(vs,v)),**dict(zip(self.p,w))}
            if balanced:
                f.update({inv(i):inv(t) for i,t in f.items()})
            f.update({inv(i):inv(f[i]) for i in self.p})
            f.update({a:read(self.local(f,a)) for a in both(self.e)})
            if all(read(self.local(f,u))==f[u] for u in both(self.v)):
                yield f

    def tick(self,a,b,mode):
        fa,fb=self.step(a),self.step(b)
        for u in both(self.p):
            h,k=self.local(a,u),self.local(b,u)
            x={"sum":add(h,k),"minus":add(h,inv(k)),"one":h,"flip":inv(add(h,k))}[mode]
            fa[u]=fb[u]=read(x)
        return fa,fb

    def trace(self,a,b,mode):
        seen={}
        log=[]
        while True:
            key=self.word(a,self.nodes),self.word(b,self.nodes)
            if key in seen:
                check(seen[key]==len(log)-1)
                return log
            seen[key]=len(log)
            log.append(self.word(a,self.p))
            check(len(log)<=10)
            a,b=self.tick(a,b,mode)

def panel_test(graph,states):
    # Inversion partners convey the same trit up to a known sign.
    cols=[tuple(s[i][p] for s in states) for i in (0,1) for p in graph.v+graph.e]
    @lru_cache(None)
    def fits(ids,k):
        if len(ids)<=1:return True
        if len(ids)>3**k:return False
        for col in cols:
            groups=[tuple(i for i in ids if col[i]==t) for t in T]
            if all(fits(g,k-1) for g in groups):
                return True
        return False
    possible=fits(tuple(range(27)),3)
    check(possible==graph.cube)
    print("adaptive triple",possible)
    if graph.cube:
        signatures=set()
        for a,b in states:
            # First read a difference and a sum, then cancel known coordinates.
            i,j=a["0+-"],a["0++"]
            y,z=inv(add(i,j)[0]),add(i,inv(j))[0]
            if y=="0": u="++0"
            elif z=="0": u="+0+"
            else: u="++-" if y==z else "+++"
            x=inv(a[u]) if support(u)==2 else a[u]
            check(x+y+z==graph.word(graph.step(a),P))
            signatures.add((i,j,a[u]))
        check(len(signatures)==27)
    if not graph.cube: check(len(set(zip(cols[0],cols[1],cols[2],cols[10])))==27)
    best=max(len(set(zip(*g))) for g in combinations(cols,3))
    success=sum(len(set(zip(*g)))==27 for g in combinations(cols,4))
    check(best==23 and success==(256 if graph.cube else 912))
    return best,success

def census(G):
    count=Counter()
    neutral=[]
    isolated=0
    hidden=0
    for w in words(3):
        options=[(f,G.inputs(f)) for f in G.candidates(w)]
        isolated+=sum(G.step(f)==f for f,h in options)
        for (a,h),(b,k) in product(options,repeat=2):
            if "".join(read(add(i,j)) for i,j in zip(h,k))!=w: continue
            check(G.tick(a,b,"sum")==(a,b))
            count[(G.step(a)!=a)+(G.step(b)!=b)]+=1
            hidden+=any(t=="0" and z!="0" for t,z in zip(w,h))
            if w==C:neutral.append((a,b))
    print("Fixed: isolated, joined, changes(0/1/2), cancellation",isolated,sum(count.values()),[count[i] for i in range(3)],hidden)
    check(len(neutral)==27)
    check((isolated,count)==((75,{0:243,1:192,2:122}) if G.cube else (61,{0:227,1:472,2:138})))
    check(hidden==(74 if G.cube else 90))
    hist=Counter()
    rows=[]
    for a,b in neutral:
        h=G.inputs(a)
        check(G.inputs(b)==opposite(h))
        aa,bb=G.step(a),G.step(b)
        y=G.word(aa,G.p)
        r=support(y)
        check(G.word(bb,G.p)==inv(y) and G.step(aa)==aa and G.step(bb)==bb)
        check(G.trace(a,b,"flip")==[C])
        seq=G.trace(a,b,"minus")
        oneway=G.trace(a,b,"one")
        check(seq==([C] if r==0 else [C,y] if r==1 else [C]+[y]*4+[C]))
        check(oneway==([C] if r==0 else [C,y] if r==1 else [C]+[y]*5))
        hist[r]+=1
        if G.cube:
            check(all(b[p]==inv(a[p]) for p in G.nodes))
            for p in G.nodes:
                v=sgn_dot(p,y)
                check(aa[p]==(inv(v) if support(p)==2 else v))
            v=G.word(a,G.v)
            for i,t in enumerate(y):
                projected=total(d if p[i]=="+" else inv(d) for d,p in zip(v,V))
                twice=add(t,t)
                check(projected==(add(twice,twice) if r==1 else twice))
            factor={0:"0",1:"++",2:"+0",3:"+-"}[r]
            check(h==tuple("0" if t=="0" else inv(factor) if t=="+" else factor for t in y))
        else:
            # H times the four signed vertex sums is exactly twice h.
            m=[inv(G.local(a,u)) for u in G.v]
            for i,t in enumerate(h):
                check(total(d if v[i]=="+" else inv(d) for d,v in zip(m,V))==add(t,t))
        rows.append([54 if G.cube else 50,G.word(a,G.v),G.word(b,G.v),G.word(a,G.e),G.word(b,G.e),
                     *map(dec,h),y,inv(y)," ".join(seq)])
    check(hist==({0:1,1:6,2:12,3:8} if G.cube else {0:9,1:6,2:12}))
    print("Zero seam: counts by number of active axes",dict(sorted(hist.items())))
    if G.cube:
        check({row[8] for row in rows}==set(words(3)))
    print("Best fixed triple / successful panels of four:",panel_test(G,neutral))
    return rows

def control(G):
    hist=Counter(tuple(G.local(a,p) for p in both(G.p)) for a in G.candidates(C,False))
    n=sum(v*hist[opposite(k)] for k,v in hist.items())
    print("Without antipodal constraint: local candidates, joined neutral states",sum(hist.values()),n)
    check(n==(1085 if G.cube else 2605))

if __name__=="__main__":
    for a,b in product(words(3),repeat=2):
        check(dec(add(a,b))==dec(a)+dec(b))
    rows=[]
    for cube in (False,True):
        g=Graph(cube)
        print("Graph",54 if cube else 50)
        rows+=census(g)
        control(g)
    if "--csv" in sys.argv:
        with Path("states.csv").open("x",encoding="utf-8",newline="") as file:
            table=csv.writer(file)
            table.writerow("edges VA VB EA EB hx hy hz split_A split_B reverse_B".split())
            table.writerows(rows)
    print("K-SCSL 02 PASS")
