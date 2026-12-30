"""Integral seam periods and projective incidence on the three-periodic cube."""
from itertools import permutations, product, combinations
from verify_kscsl import X, C, lap, dot

I = range(3)
E = [(x,i) for x in X for i in I]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def step(x,i):
    return x[:i]+((x[i]+2)%3-1,)+x[i+1:]


def period(b,x,i):
    y = step(x,i)
    return b[x,i]+b[y,i]+b[step(y,i),i]


def closed(b):
    return all(b[x,i]+b[step(x,i),j]==b[x,j]+b[step(x,j),i]
               for x in X for i,j in combinations(I,2))


def rank3(cols):
    pivots = {}
    for col in cols:
        v = [x%3 for x in col]
        while any(v):
            i = next(k for k,a in enumerate(v) if a)
            if i not in pivots:
                pivots[i] = [a*v[i]%3 for a in v]
                break
            v = [(a-v[i]*b)%3 for a,b in zip(v,pivots[i])]
    return len(pivots)


def main():
    squares = []
    for x in X:
        for i,j in combinations(I,2):
            pos = ((x,i),(step(x,i),j))
            neg = ((x,j),(step(x,j),i))
            squares.append([int(e in pos)-int(e in neg) for e in E])
    gradients = [[int(step(x,i)==p)-int(x==p) for x,i in E] for p in X]
    require((rank3(gradients),rank3(squares))==(26,52),"boundary ranks")
    axes = [tuple(int(i==j) for i in I) for j in I]
    forms = {}
    for a in X:
        f = {x:dot(x,a) for x in X}
        require(lap(list(f.values()))==list(f.values()),"open eigenfunction")
        df = {(x,i):f[step(x,i)]-f[x] for x,i in E}
        h = {(x,i):a[i] for x,i in E}
        b = {e:(h[e]-df[e])//3 for e in E}
        require(all(3*b[e]==h[e]-df[e] for e in E) and closed(b),"integral seam")
        require(all(period(df,x,i)==0 and period(h,x,i)==3*a[i] and
                    period(b,x,i)==a[i] for x,i in E),"all translates")
        forms[a] = b
    require(rank3(gradients+[list(forms[a].values()) for a in axes])==29,"cohomology")
    for a,p in product(X,repeat=2):
        pairing = sum(p[i]*period(forms[a],X[C],i) for i in I)
        require(pairing==dot(a,p),"cycle pairing")
    for order in permutations(I):
        for signs in product((-1,1),repeat=3):
            def move(x):
                return tuple(s*x[j] for s,j in zip(signs,order))
            for a in axes:
                for x,i in E:
                    k = order.index(i)
                    s = signs[k]
                    base = move(x if s==1 else step(x,i))
                    require(forms[move(a)][base,k]*s==forms[a][x,i],"signed edge transport")
    print("Winding PASS | ranks 26,52 | 729 pairings | 48 signed permutations")


if __name__=="__main__":
    main()
