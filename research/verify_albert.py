"""Real Albert algebra, trace metric, and two parity-compatible frames."""
from itertools import permutations
from math import sqrt
from random import Random
from verify_jordan_parity import X,coordinates,unit,dot,require

ZERO = (0,)*8


def conj(x):
    return (x[0],)+tuple(-t for t in x[1:])


def add(x,y):
    return tuple(a+b for a,b in zip(x,y,strict=True))


def scale(x,t):
    return tuple(t*a for a in x)


def quat(a,b):
    w,x,y,z = a
    r,s,t,u = b
    return (w*r-x*s-y*t-z*u,w*s+x*r+y*u-z*t,
            w*t-x*u+y*r+z*s,w*u+x*t-y*s+z*r)


def mul(x,y):
    a,b,c,d = x[:4],x[4:],y[:4],y[4:]
    return (add(quat(a,c),scale(quat(conj(d),b),-1))+
            add(quat(d,a),quat(b,conj(c))))


def hermitian(v):
    a,b,c = [(t,)+(0,)*7 for t in v[:3]]
    x,y,z = [scale(v[i:i+8],1/sqrt(2)) for i in (3,11,19)]
    return ((a,z,conj(y)),(conj(z),b,x),(y,conj(x),c))


def jordan(a,b):
    def entry(i,j):
        out = ZERO
        for k in range(3):
            out = add(out,add(mul(a[i][k],b[k][j]),mul(b[i][k],a[k][j])))
        return scale(out,0.5)
    return [[entry(i,j) for j in range(3)] for i in range(3)]


def invariants(h):
    a,b,c = (h[i][i][0] for i in range(3))
    x,y,z = h[1][2],h[2][0],h[0][1]
    xx,yy,zz = (dot(v,v) for v in (x,y,z))
    return (a+b+c,a*b+b*c+c*a-xx-yy-zz,
            a*b*c-a*xx-b*yy-c*zz+2*mul(mul(x,y),z)[0])


def validate(v):
    h = hermitian(v)
    tr,q,det = invariants(h)
    h2 = jordan(h,h)
    h3 = jordan(h2,h)
    require(abs(sum(h2[i][i][0] for i in range(3))-dot(v,v))<1e-10,"trace metric")
    for i in range(3):
        for j in range(3):
            for k in range(8):
                r = h3[i][j][k]-tr*h2[i][j][k]+q*h[i][j][k]
                require(abs(r-det*(i==j and k==0))<1e-10,"characteristic identity")
    return det


def axis_frame():
    # S3-compatible restriction to center, two contrasts and xyz.
    # Permuting rows and columns cyclically fixes only equal blocks.
    # A transposition conjugates the common octonion, so it must be real.
    for sign in (-1,1):
        for diag in ((0,0,0),(0,1,-1),(2,3,-4)):
            block = [sign/sqrt(3)]+[0]*7
            t = sign/sqrt(6)
            det = validate(list(diag)+3*block)
            a,b,c = diag
            require(abs(det-(a*b*c-(a+b+c)*t*t+2*t**3))<1e-12,"equal blocks")
            h = hermitian(list(diag)+3*block)
            for perm in permutations(range(3)):
                hp = hermitian([diag[i] for i in perm]+3*block)
                require(all(hp[i][j]==h[perm[i]][perm[j]] for i in range(3)
                            for j in range(3)), "axis exchange")
    # Trace of a 3-cycle in the raw permutation representations.
    fixed = sum((x,y,z)==(y,z,x) for x,y,z in X)
    require(fixed==3,"three fixed sites")


def main():
    axis_frame()
    anti = [X.index(tuple(-v for v in x)) for x in X]
    u = unit([x*y*z for x,y,z in X])
    rows = coordinates(anti,u)
    rng = Random(27)
    for _ in range(40):
        v = [rng.choice((-1,0,1)) for _ in X]
        w = [v[i]+2*dot(u,v)*e for i,e in zip(anti,u)]
        a,b = ([dot(r,t) for r in rows] for t in (v,w))
        require(abs(validate(a)-validate(b))<1e-10,"modified parity")
    # Same input, same diagonal and trace norm. Exchange octonion blocks
    # 23 and 12 without permuting diagonal axes. Both intertwine parity.
    d = unit([y*y-z*z for x,y,z in X])
    v = [dot(r,add(d,u)) for r in rows]
    other = v[:3]+v[19:27]+v[11:19]+v[3:11]
    first,second = validate(v),validate(other)
    require(abs(first)<1e-12 and abs(second-1/(2*sqrt(2)))<1e-12,
            "frame dependence")
    print(f"Albert PASS | two frames, same field: det={first:.9f}, {second:.9f}")


if __name__ == "__main__":
    main()
