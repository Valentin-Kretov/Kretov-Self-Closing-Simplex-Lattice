"""K5 scalar field with a marked tetrahedral face. Python 3.10+, no dependencies."""
from cmath import sqrt as csqrt
from math import pi, sin, sqrt
from verify_kscsl import X

MATCH = (((0,1),(2,3)), ((0,2),(1,3)), ((0,3),(1,2)))


def require(ok, label):
    if not ok:
        raise ValueError(label)


def channels(x):
    return [sum((x[i]-x[j])**2 for i,j in pair) for pair in MATCH]


def projection():
    # Normalized axial modes h_i/sqrt(54). Both ends of a port have the same row.
    b = [[2-3*t*t for t in x] for x in X if sum(map(abs,x)) == 1 and 1 in x]
    for i,r in enumerate(b):
        for j,s in enumerate(b):
            require(sum(x*y for x,y in zip(r,s)) == 9*(i == j), "port Gram")
    # Thus the projected perturbation from weights Q on paired ports has
    # eigenvalues (2*9/54)*Q. Check all three columns for a harmonic input.
    u,v = (-1,-1,1,1), (-1,0,0,1)
    means = [(x+y)//2 for x,y in zip(channels(u),channels(v))]
    require(means == [1,5,6], "harmonic readout")
    k = [[sum(2*w*r[i]*r[j] for w,r in zip(means,b)) for j in range(3)] for i in range(3)]
    for w,r in zip(means,b):
        require([sum(a*x for a,x in zip(row,r)) for row in k] == [18*w*x for x in r],
                "projected splitting")


def period(a):
    # Energy quadrature x=a sin(t) removes the turning-point singularity.
    def sample(t):
        s = sin(t)**2
        return 1/sqrt(6-2*a*a*(1+s)+a**4*(1+s+s*s))
    n = 256
    return 2*pi*sum(sample((i+0.5)*pi/(2*n)) for i in range(n))/n


def rk4(fun,x,dt):
    def shift(k, h):
        return [v+h*w for v,w in zip(x,k)]
    a = fun(x)
    b = fun(shift(a,dt/2))
    c = fun(shift(b,dt/2))
    d = fun(shift(c,dt))
    return [v+dt*(i+2*j+2*k+l)/6 for v,i,j,k,l in zip(x,a,b,c,d)]


def rhs(y):
    # Full K5 trajectory, three channel integrals and 6x6 transverse fundamental matrix.
    x = y[:5]
    total = sum(x)
    acceleration = [total-6*t+4*t**3-3*t**5 for t in x]
    h = [6-12*x[i]**2+15*x[i]**4 for i in (0,1,4)]
    m = y[13:31]
    sums = [2*m[j]+2*m[j+6]+m[j+12] for j in range(6)]
    return y[5:10]+acceleration+channels(x)+y[31:]+[
        sums[i%6]-h[i//6]*t for i,t in enumerate(m)]


def spectral_radius(m):
    # Reciprocal pairs (lambda,1/lambda) give three roots z=lambda+1/lambda.
    # tr(M^2)=sum z^2-6, tr(M^3)=sum z^3-3 sum z.
    def mul(a,b):
        return [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]
    def trace(a):
        return sum(a[i][i] for i in range(6))
    def form(i,j):
        return (2,2,1)[i%3]*(int(j==i+3)-int(i==j+3))
    j = [[form(a,b) for b in range(6)] for a in range(6)]
    sym = mul(list(zip(*m)),mul(j,m))
    require(max(abs(x-y) for r,s in zip(j,sym) for x,y in zip(r,s)) < 1e-7, "symplectic form")
    m2 = mul(m,m)
    a = trace(m)
    p2,p3 = trace(m2)+6,trace(mul(m2,m))+3*a
    b = (a*a-p2)/2
    c = (p3-a*p2+b*a)/3
    # Durand-Kerner for the cubic. Validate Vieta identities and residuals.
    def poly(t):
        return ((t-a)*t+b)*t-c
    z = [4+0j,-2+3j,-2-3.1j]
    for _ in range(100):
        z = [t-poly(t)/((t-z[i-1])*(t-z[i-2])) for i,t in enumerate(z)]
        if max(map(abs,map(poly,z)))<1e-13:
            break
    require(max(map(abs,map(poly,z)))<1e-10 and abs(sum(z)-a)<1e-9 and
            abs(z[0]*z[1]*z[2]-c)<1e-9 and
            abs(z[0]*z[1]+z[1]*z[2]+z[2]*z[0]-b)<1e-9, "cubic")
    return max(abs((t+sign*csqrt(t*t-4))/2) for t in z for sign in (-1,1))


def orbit(a,steps,den=6):
    require(steps%den==0, "phase grid")
    t = period(a)
    dt = t/steps
    b,p = a,0.
    for _ in range(steps//den):
        b,p = rk4(lambda v:[v[1],-6*v[0]+4*v[0]**3-3*v[0]**5],[b,p],dt)
    start = [a,b,-b,-a,0.,0.,p,-p,0.,0.]
    y = start+[0.]*3+[float(i==j) for i in range(6) for j in range(6)]
    for _ in range(steps):
        y = rk4(rhs,y,dt)
    error = max(abs(x-z) for x,z in zip(start,y[:10]))
    require(error<2e-8, "return error")
    means = [v/t for v in y[10:13]]
    require(abs(means[0]+means[1]-means[2])<1e-9, "pair sum")
    matrix = [y[i:i+6] for i in range(13,49,6)]
    return t, means, spectral_radius(matrix), error


def main():
    projection()
    # For A=1 the phase quadrature is invariant under t -> pi/2-t.
    # Therefore a(t)^2+a(t+T/4)^2=1 and mean(Q3)=4.
    print("A period Q1 Q2 Q3 transverse_radius return_error")
    for a in (0.25,0.5,0.75,1,1.25):
        t,q,r,e = orbit(a,1536)
        _,qc,rc,_ = orbit(a,768)
        require(abs(r-rc)<1e-6 and max(abs(x-y) for x,y in zip(q,qc))<1e-7,
                "resolution")
        require(0<q[0]<q[1]<q[2], "three period averages")
        require(abs(r-1)<1e-7 if a==1 else r>1.01, "transverse control")
        if a == 1:
            require(abs(q[2]-4)<1e-9, "quarter-shift identity")
        print(*(f"{x:.9f}" for x in (a,t,*q,r)), f"{e:.2e}")
    _,q,_,_ = orbit(1.,1536,4)
    require(abs(q[0]-q[1])<1e-8, "quarter-period symmetry")
    print("K5 PASS | period means | transverse Floquet | quarter-period control")


if __name__ == "__main__":
    main()
