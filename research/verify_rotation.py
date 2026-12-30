"""Coupled rotating background. Exact bounds plus a separate numerical illustration."""
from fractions import Fraction as R
from itertools import combinations
import numpy as np
from verify_kscsl import X, C, edges

low, high = R(99,100), R(101,100)
s, g, b = R(5,4), R(3,10), R(1,5)


def f(t):
    return (t-1)*(3*t-1)


sigma2 = f(s)
d = 3-sigma2


def bounds():
    # sqrt(27)<6 and 1/sqrt(6)<1/2; constants rounded outward.
    assert d == R(37,16) and sigma2 == R(11,16)
    row_force = g*(g*high + b*6*(high-1))/d
    assert row_force < min((sigma2-f(s*low**2))*low,
                           (f(s*high**2)-sigma2)*high)
    t = s*low**2
    assert t>1 and f(t)-sigma2+2*t*(6*t-4) > (g*g+b*b)/d
    margin = low**2-27*high**2*g*b/(2*d)
    assert margin>0
    weights = (1,3,9)
    assert all(v>sum(weights[:i]) for i,v in enumerate(weights))
    print("Exact box force bound, phase margin:",row_force,margin)


def profile(periodic):
    P = np.asarray(X,dtype=float)
    F = P/np.sqrt(18)
    U = float(b)*F
    U[C] += float(g)*np.array([1,3,9])/np.sqrt(91)
    L = np.zeros((27,27))
    links = list(edges)
    if periodic:
        for i,p in enumerate(X):
            for k in range(3):
                if p[k]==1:
                    links.append((i,X.index(p[:k]+(-1,)+p[k+1:])))
    assert len(links) == (81 if periodic else 54)
    for i,j in links:
        L[i,i]+=1
        L[j,j]+=1
        L[i,j]-=1
        L[j,i]-=1
    H = L-U@U.T/float(d)
    y = np.ones(27)
    for _ in range(8):
        t = float(s)*y*y
        h = f(t)-float(sigma2)
        y -= np.linalg.solve(H+np.diag(h+2*t*(6*t-4)), H@y+h*y)
    assert float(low)<min(y)<=max(y)<float(high)
    phase = H+np.diag(f(float(s)*y*y)-float(sigma2))
    error = np.linalg.norm(phase@y,np.inf)
    assert error<1e-12
    eig = np.linalg.eigvalsh(phase)
    assert abs(eig[0])<1e-12 and eig[1]>0
    print(len(links), "links, min/center/max", min(y), y[C], max(y),
          "odd contrast", np.linalg.norm(F.T@y), "residual",error)
    assert np.linalg.norm(F.T@y)>0.001
    assert np.array([1,3,9])@(F.T@y)>0
    assert np.allclose(L@F,(3 if periodic else 1)*F)


def shell():
    triples = [t for t in combinations([i for i in range(27) if i!=C],3)
               if all(sum(X[i][k] for i in t)==0 for k in range(3))]
    # A nonzero minor mod 101 certifies rank >= 23 over the rationals.
    A = [[int(i in t) for i in range(27) if i!=C] for t in triples]
    assert len(A)==44
    assert all(sum(a*x[j] for a,x in zip(row,X[:C]+X[C+1:]))==0
               for row in A for j in range(3))
    rank=0
    for col in range(26):
        j=next((k for k in range(rank,len(A)) if A[k][col]%101),None)
        if j is None:
            continue
        A[rank],A[j]=A[j],A[rank]
        pivot=A[rank]
        for k in range(rank+1,len(A)):
            row=A[k]
            A[k]=[(x*pivot[col]-y*row[col])%101 for x,y in zip(row,pivot)]
        rank+=1
    assert rank==23


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    bounds()
    shell()
    profile(False)
    profile(True)
