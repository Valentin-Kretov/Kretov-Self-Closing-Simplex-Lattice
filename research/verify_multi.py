"""All unit-strength subsets of 12 unoriented noncentral Delta(27) links."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import acos, atan2, cos, degrees, pi, sqrt
from verify_delta_cp import IX, link, loop, require


def invariant(r):
    return 27*r*r*(1-r)**2/(1-r+r*r)**3


def evaluate(coords, counts):
    # Upper cyclic entries are pairs (2 Re, 2 Im/sqrt(3)).
    u,v,w,a,b,c,d,e,f = coords
    A,B,C = a*a+3*b*b,c*c+3*d*d,e*e+3*f*f
    p4 = 2*(u*u+v*v+w*w)+A+B+C
    q4 = 4*u*v*w-u*B-v*C-w*A+a*c*e-3*(a*d*f+b*c*f+b*d*e)
    require(p4%4==q4%4==0 and u+v+w==0,"integer cubic")
    p,q = p4//4,q4//4
    disc = 4*p**3-27*q*q
    require(disc>=0,"Hermitian")
    if not disc:
        counts["degenerate"]+=1
        return
    counts["simple"]+=1
    cp = a*c*f+a*d*e+b*c*e-3*b*d*f != 0
    m,n,o = (complex(x,y*sqrt(3))/2 for x,y in ((a,b),(c,d),(e,f)))
    h = [[u,m,o.conjugate()],[m.conjugate(),v,n],[o,n.conjugate(),w]]
    require(cp==(abs(loop(h).imag)>1e-9),"loop")
    counts["CP"]+=cp
    t = sqrt(p/3)
    phi = acos(q/(2*t**3))/3
    L = sorted(2*t*cos(phi+2*pi*i/3) for i in IX)
    r = (L[1]-L[0])/(L[2]-L[0])
    require(abs(invariant(r)-disc/p**3)<1e-10,"gap identity")
    # Positive determinant selects r < 1/2.
    ok = q>0 and invariant(F(7236,259200))<=F(disc,p**3)<=invariant(F(7823,245400))
    if ok:
        require(coords==(-2,-1,3,0,0,4,0,0,0) or coords==(-2,-1,3,0,0,-4,0,0,0),"block")
    counts["ratio"]+=ok
    counts["ratio+CP"]+=ok and cp

    def prob(i,k):
        x = L[k]
        return (sum(abs(z)**2 for z in h[i])+x*h[i][i].real+x*x-p)/(3*x*x-p)
    for i in IX:
        require(abs(sum(prob(i,k) for k in IX)-1)<1e-9,"projector sum")
    y = prob(0,2)
    if not 0.02070<=y<=0.02420:
        return
    counts["theta13"]+=1
    x,z = prob(0,1)/(1-y),prob(1,2)/(1-y)
    if not (.2893<=x<=.3295 and .432<=z<=.587):
        return
    counts["angles"]+=1
    scale = sqrt(x*(1-x)*z*(1-z)*y)
    sine = loop(h).imag/(sqrt(disc)*(1-y)*scale)
    cosine = (prob(1,0)-x*(1-z)-(1-x)*z*y)/(2*scale)
    require(abs(sine*sine+cosine*cosine-1)<1e-8,"phase")
    delta = degrees(atan2(sine,cosine))%360
    counts["joint"]+=ok and 185.4<=delta<=191.4


def main():
    terms = []
    for label in product(IX,repeat=3):
        if label[:2]==(0,0) or label>=tuple(-x%3 for x in label):
            continue
        a,b,c = label
        def entry(i,j):
            return ((2,0),(-1,1),(-1,-1))[(c+a*b-b*j)%3] if i==(j+a)%3 else (0,0)
        def pair(i,j):
            x,y = entry(i,j)
            u,v = entry(j,i)
            return -x-u,v-y
        w = link(*label)
        for i,j in product(IX,repeat=2):
            x,y = pair(i,j)
            require(abs(complex(x,y*sqrt(3))/2+w[i][j]+w[j][i].conjugate())<1e-12,"link")
        terms.append(tuple(pair(i,i)[0]//2 for i in IX)+pair(0,1)+pair(1,2)+pair(2,0))
    require(len(terms)==12 and not any(map(sum,zip(*terms))),"complete sum")
    counts = Counter()
    for sign in (-1,1):
        g = (-2,-1,3,0,0,2*sign,0,0,0)
        for mask in range(4096):
            if mask.bit_count()<2:
                continue
            chosen = [m for k,m in enumerate(terms) if mask>>k&1]
            h = tuple(map(sum,zip(g,*chosen)))
            evaluate(h,counts)
    require(counts==Counter(simple=8166,CP=4788,ratio=4,theta13=201),"regression")
    print("Multi-link:",dict(counts))
    require(counts["simple"]+counts["degenerate"]==8166 and not counts["joint"],"census")


if __name__=="__main__":
    main()
