"""Five graph Laplacians. Exact integer tests without an eigensolver."""
from itertools import combinations, product
from math import gcd
from verify_hidden import Graph, C, V, P, both, inv, pairs
from verify_kscsl import X, N


def require(ok, label):
    if not ok:
        raise ValueError(label)


def lap(a, v):
    return [sum(v[i]-v[j] for j in row) for i,row in enumerate(a)]


def rank(rows):
    # Fraction-free elimination with primitive integer rows.
    pivots = {}
    for row in rows:
        for i in sorted(pivots):
            if row[i]:
                p = pivots[i]
                row = [p[i]*x-row[i]*y for x,y in zip(row,p)]
        if any(row):
            d = gcd(*row)
            pivots[next(i for i,x in enumerate(row) if x)] = [x//d for x in row]
    return len(pivots)


def inspect(label, a, c, corner, expected):
    require(len(a)==27 and all(i not in row and len(set(row))==len(row) and
            all(i in a[j] for j in row) for i,row in enumerate(a)), label)
    v = [int(i==c) for i in range(27)]
    rows = []
    for _ in a:
        rows.append(v)
        v = lap(a,v)
    q = [1-27*x for x in rows[0]]
    visible = rank(rows)
    degrees = list(map(len,a))
    result = (sum(degrees)//2, degrees[c], degrees[corner], visible,
              lap(a,q)==[27*x for x in q])
    require(result==expected,(label,result))
    print(label, result, "hidden",27-visible)
    return rows


def incidence():
    # Match the two tetrahedral diagonals at every face to its four corners.
    m, g = Graph(False), Graph(True)
    address = dict(zip(both(m.v),both(V)))
    for k,(i,j) in enumerate(pairs[:3]):
        face = "".join(x if x==y else "0" for x,y in zip(V[i],V[j]))
        address[inv(m.p[k])] = face
        address[m.p[k]] = inv(face)
    for u,x in product(both(m.v),both(m.p)):
        v,p = address[u],address[x]
        incident = int(all(b=="0" or b==a for a,b in zip(v,p)))
        for graph,start,end,mult in [(m,u,x,1),(g,v,p,2)]:
            paths = set(graph.n[start]) & set(graph.n[end]) & set(both(graph.e))
            require(len(paths)==mult*incident,(start,end))
    # Each face contains two diagonals or four sides. Count outgoing links
    # once per local edge, then once per endpoint of that edge.
    for graph,scale in [(m,1),(g,2)]:
        for port in both(graph.p):
            edges = set(graph.n[port]) & set(both(graph.e))
            ends = [v for e in edges for v in graph.n[e] if v in both(graph.v)]
            require(C in graph.n[port] and len(edges)==2*scale and
                    len(set(ends))==4 and len(ends)==4*scale, "port reduction")
    return m


def projective():
    points = {min(x,tuple(-u for u in x)) for x in X if any(x)}
    lines = [{x for x in points if sum(i*j for i,j in zip(x,p))%3==0} for p in points]
    require(len(points)==13 and all(len(l)==4 for l in lines) and
            all(len(a&b)==1 for a,b in combinations(lines,2)), "PG(2,3)")


def main():
    m = incidence()
    projective()
    a = [[m.nodes.index(v) for v in m.n[u]] for u in m.nodes]
    inspect("Matrix",a,m.nodes.index(C),m.nodes.index(m.v[0]),(50,14,4,4,False))
    c = X.index((0,0,0))
    corner = X.index((1,1,1))
    def graph(rule):
        return [[j for j,y in enumerate(X) if rule([abs(i-k) for i,k in zip(x,y)])] for x in X]
    h = graph(lambda d:d.count(0)==2)
    b = graph(lambda d:max(d)==1)
    k = graph(any)
    r = inspect("open",N,c,corner,(54,6,3,4,False))
    t = inspect("periodic",h,c,corner,(81,6,6,4,False))
    u = inspect("Chebyshev",b,c,corner,(158,26,7,2,True))
    w = inspect("complete",k,c,corner,(351,26,26,2,True))
    for j in range(27):
        require(27*r[j][c]==27*t[j][c]==sum(n*x**j for n,x in
                zip((1,6,12,8),(0,3,6,9))),"four weights")
        require(27*u[j][c]==27*w[j][c]==0**j+26*27**j,"two weights")
    for step in range(5):
        v = r[0]
        for j in range(10):
            # Integer operator 4 L(step/4).
            require(27*v[c]==0**j+sum(n*((4-step)*x+27*step)**j
                    for n,x in zip((6,12,8),(3,6,9))),"closure")
            v = [(4-step)*x+step*y for x,y in zip(lap(N,v),lap(k,v))]
    print("PASS | 48 corner-face pairs | PG(2,3) | center moments | closure")


if __name__ == "__main__":
    main()
