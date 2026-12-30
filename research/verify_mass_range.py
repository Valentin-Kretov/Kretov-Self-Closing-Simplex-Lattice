"""Two branches and static source response of section 9.4, G=0."""
import sympy as sp

s,x,z=sp.symbols('s X z',real=True)
q=(s-1)*(3*s-1)
M=4*s*(3*s-2)
D=M+4*q
rho=(s*q+s*(s-1)**2)/2
P=(x+M-z)*(x-z)-4*q*z


def eq(expr,expected):
    if sp.simplify(expr-expected)!=0:
        raise ValueError((expr,expected))


def main():
    eq(rho,s*(s-1)*(2*s-1))
    slopes=[]
    for gap in (0,D):
        eq(P.subs({x:0,z:gap}),0)
        slopes.append(sp.factor((-P.diff(x)/P.diff(z)).subs({x:0,z:gap})))
    lo,hi=slopes
    eq(lo,M/D)
    eq(hi-lo,8*q/D)
    eq(lo+hi,2)
    for value,target in zip((lo,hi,sp.sqrt(D)/2),(-2,2,3)):
        eq((value.diff(s)/rho.diff(s)).subs(s,1),target)
    for value,(num,den) in zip((lo,hi,D,lo/hi),((35,46),(57,46),(23,2),(35,57))):
        eq(value.subs(s,sp.Rational(5,4)),sp.Rational(num,den))
    static=sp.diag(x+M,x).inv()
    eq(sp.limit(x*static[0,0],x,0),0)
    eq(sp.limit(x*static[1,1],x,0),1)
    eq((x/P.subs(z,0)).cancel(),1/(x+M))
    # Independent zero-background model with central oscillator.
    u,b=sp.symbols("u b")
    eq(u**2+4*b**2+2*u*b/5,4*(b+u/20)**2+sp.Rational(99,100)*u**2)
    from verify_kscsl import N,C
    L=sp.zeros(len(N))
    for i,adj in enumerate(N):
        L[i,i]=len(adj)
        for j in adj:
            L[i,j]=-1
    H=L+sp.eye(len(N))
    H[C,C]-=sp.Rational(1,100)
    if max(sum(abs(e) for e in row) for row in H.inv().tolist())>sp.Rational(100,99):
        raise ValueError("static bound")
    print("G=0 | slopes sum 2 | s=5/4: 35/46, 57/46 | mass ratio 35/57")
    print("Weak density slopes -2, +2, +3 | static residues 0, 1")


if __name__=='__main__':
    main()
