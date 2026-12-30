"""Structural tests without measured masses or mixing angles. Python 3.10+."""
from itertools import product
from math import acos, cos, isclose, pi, sqrt
from verify_simplex_orbit import MATCH,channels,require
from verify_albert import validate

I = range(3)


def near(x,y):
    require(isclose(x,y,abs_tol=1e-11,rel_tol=1e-11), (x,y))


def mul(x,y):
    return [[sum(x[i][k]*y[k][j] for k in I) for j in I] for i in I]


def catalogue():
    neutral = [v for v in product((-1,0,1), repeat=4) if sum(v)==0]
    for u,v in product(neutral,repeat=2):
        doubled = [x+y for x,y in zip(channels(u),channels(v))]
        if len(set(doubled))!=3:
            continue
        p = sorted(I,key=doubled.__getitem__,reverse=True)
        # Reconstruct the axes using both halves of each tetrahedral partition.
        def coords(x):
            return [sum(x[k] for k in MATCH[j][0])-sum(x[k] for k in MATCH[j][1])
                    for j in p]
        a,b = coords(u),coords(v)
        require(not any(t%2 for t in a+b),"neutral halves")
        z = [complex(x//2,y//2) for x,y in zip(a,b)]
        yield [doubled[i]//2 for i in p],z


def main():
    signs = set()
    count = 0
    for q,z in catalogue():
        count += 1
        require(q==[6,5,1],"neutral channels")
        h = [[x*y.conjugate() for y in z] for x in z]
        g = [[x.real for x in row] for row in h]
        require(z[0]==0 and mul(h,h)==[[6*x for x in r] for r in h],"complex rank one")
        require(g[1][1]==1 and g[2][2]==5 and abs(g[1][2])==1,"real covariance")
        require(abs(h[1][2].imag)==2,"oriented area")
        signs.add((g[1][2],h[1][2].imag))
        # A symmetric common link has equal e-mu and e-tau moduli.
        # Its product with D on the two sides can split them.
        d = [x-4 for x in q]
        k = [[int(i!=j) for j in I] for i in I]
        link = [[(d[i]+d[j])*k[i][j] for j in I] for i in I]
        require(link[0]==[0,3,-1],"anticommutator")
        for t in (-1,0,1):
            m = [[h[i][j]+t*k[i][j] for j in I] for i in I]
            require(abs(m[0][1])==abs(m[0][2]),"equal electron links")
            near((m[0][1]*m[1][2]*m[2][0]).imag,t*t*h[1][2].imag)
    require(count==96 and len(signs)==4,"catalogue")
    # Positive diagonal square-root readout, unit mean, balanced Koide norm.
    d = [2,1,-3]
    x = [1-sqrt(3/sum(t*t for t in d))*t for t in d]
    require(min(x)>0,"positive branch")
    near(sum(t*t for t in x)/sum(x)**2,2/3)
    det = validate([t-1 for t in x]+[0]*24)
    theta = acos(sqrt(2)*det)/3
    for t,j in zip(x,(1,2,0)):
        near(t,1+sqrt(2)*cos(theta+2*pi*j/3))
    r = (3-sqrt(5))/(3+sqrt(5))
    print("Neutral sectors PASS | 96 inputs | complex rank 1 | real rank 2")
    print(f"Koide diagonal theta={theta:.12f}, mu/e={(x[1]/x[0])**2:.9f}, "
          f"tau/e={(x[2]/x[0])**2:.9f}")
    print(f"Normal ratios for G and G^2: {r:.12f}, {r*r:.12f}")


if __name__ == "__main__":
    main()
