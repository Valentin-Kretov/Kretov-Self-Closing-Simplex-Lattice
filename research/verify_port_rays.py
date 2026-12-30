"""Two exact position-Verlet steps of the K-SCSL phi^6 cell."""
from fractions import Fraction as F
from itertools import combinations, product
from verify_kscsl import X, C, lap, dot, check

I = range(3)
PORT = [X.index(tuple(int(i==j) for j in I)) for i in I]
RAYS = [p for p in X if p<tuple(-v for v in p)]


def force(y):
    f = [-l-u*(u*u-1)*(3*u*u-1) for l,u in zip(lap(y[:-1]),y)]
    f[C] -= y[-1]/5
    return f+[-4*y[-1]-y[C]/5]


def orbit(p,h,a):
    opposite = tuple(-s for s in p)
    y = [a*(int(x==p)-int(x==opposite)) for x in X]+[F(0)]
    z = [u+h*h*f/2 for u,f in zip(y,force(y))]
    w = [2*v-u+h*h*f for u,v,f in zip(y,z,force(z))]
    for b in (y,z,w):
        check(b[C]==b[-1]==0 and all(b[i]==-b[26-i] for i in range(27)))
    return [tuple(b[i] for i in PORT) for b in (y,z,w)]


def witness(rows):
    edges = [(i,j) for i,j in combinations(range(13),2) if dot(rows[i],rows[j])==0]
    check(len(edges)==24)
    degree = [sum(i in e for e in edges) for i in range(13)]
    # For A=I-2P, S=(13-24/2)I + sum (degree-2)P.
    for i,j in product(I,repeat=2):
        value = int(i==j)+sum((d-2)*v[i]*v[j]/dot(v,v) for d,v in zip(degree,rows))
        check(value==F(25,3)*int(i==j))


def main():
    for h,a in product((F(1,100),F(1,200),F(1,400)),(F(1),F(1,3),F(-1))):
        rows = []
        gains = {}
        for p in RAYS:
            k = dot(p,p)
            trace = orbit(p,h,a)
            check(next(t for t,v in enumerate(trace) if any(v))==k-1)
            first = (a,a*h*h/2,a*h**4)[k-1]
            check(trace[k-1]==tuple(first*s for s in p))
            v = trace[2]
            gain = dot(v,p)/k
            check(gain and v==tuple(gain*s for s in p))
            check(gains.setdefault(k,gain)==gain)
            rows.append(v)
        witness(rows)
        if a==1:
            print("dt",h,"gains",*(format(float(gains[k]),".10g") for k in (1,2,3)))
    print("Port rays PASS | 117 trajectories | 24 orthogonal pairs | S=25/3 I")


if __name__=="__main__":
    main()
