"""Exact derivatives of a balanced velocity probe in the nonlinear cell."""
from fractions import Fraction as F
from math import comb
from verify_kscsl import X,C,N,check
from verify_diaphragm import ports,states,layer


def deriv(t,p,a,v):
    # Rows are raw derivatives, not Taylor coefficients.
    y = [[a*int(i in t) for i in range(27)]+[0],
         [v*(int(i==p)-int(i==26-p)) for i in range(27)]+[0]]
    square, cube = [], []
    def prod(b,c,n,i):
        return sum(comb(n,j)*b[j][i]*c[n-j][i] for j in range(n+1))
    for n in range(8):
        square.append([prod(y,y,n,i) for i in range(27)])
        cube.append([prod(square,y,n,i) for i in range(27)])
        z = y[n]
        r = [sum(z[j] for j in N[i])-(1+len(N[i]))*z[i]
             +4*cube[n][i]-3*prod(square,cube,n,i) for i in range(27)]
        r[C] -= F(1,5)*z[-1]
        r.append(-4*z[-1]-F(1,5)*z[C])
        y.append(r)
    return y


def address(p,q):
    return X.index(tuple(a+b for a,b in zip(X[p],X[q])))


def audit(t,p,a,v,reduce=lambda x:x):
    Q = [q for q in ports if q not in (p,26-p)]
    y = deriv(t,p,a,v)
    check(reduce(y[4][C]-6*a)==0)
    for n in (*range(7),8):
        check(all(reduce(y[n][q]-y[n][Q[0]])==0 for q in Q))
    d = 15*a**4-12*a**2
    h = (22+d)*d+10*(60*a**3-24*a)*(5*a-4*a**3+3*a**5)
    for q in Q:
        s = int(address(p,q) in t)-int(address(26-p,q) in t)
        check(reduce(y[7][q]+v*d*s)==0)
        check(reduce(y[9][q]-v*h*s)==0)
    return y


def main():
    hidden = sorted(t for t in states if layer(t)==(2,2,2))
    check(len(hidden)==8)
    for p in ports:
        Q = [q for q in ports if q not in (p,26-p)]
        for a,v in [(1,1),(F(1,2),-1),(2,F(1,3))]:
            words = set()
            for t in hidden:
                y = audit(t,p,a,v)
                amp = F(y[4][C],6)
                word = tuple(y[7][q]/(v*(12*amp**2-15*amp**4)) for q in Q)
                check(sorted(word)==[-1,0,0,1])
                i,j = address(p,Q[word.index(1)]),address(26-p,Q[word.index(-1)])
                k = X.index(tuple(-x-z for x,z in zip(X[i],X[j])))
                check(tuple(sorted((i,j,k)))==t)
                words.add(word)
            check(len(words)==8)
    print("144 exact launches | 8 words on every oriented axis")
    # Symbolic identity check on one representative.
    import sympy as sp
    a,v=sp.symbols('a v')
    y=audit(hidden[0],ports[0],a,v,sp.expand)
    vals=[sp.simplify(y[9][q].subs(a,2/sp.sqrt(5))/v)
          for q in ports if q not in (ports[0],26-ports[0])]
    check(sorted(vals)==[-sp.Rational(17856,25),0,0,sp.Rational(17856,25)])
    print("Symbolic derivatives through order 9 | exceptional gain 17856/25")


if __name__=='__main__':
    main()
