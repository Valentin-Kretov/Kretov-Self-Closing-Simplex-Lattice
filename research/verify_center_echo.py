"""One common central probe on the odd, zero-moment ternary shell.

One unit of initial velocity at the center, all other velocities zero.
The recorded values are exact time derivatives, not time steps. The
energy excludes the probe kinetic energy 1/2. Orbit representatives
suffice because the field equations commute with signed permutations
and both the drive and the reading are at the fixed point.

13 distinct preparation energies include the empty background. They
are scalar invariants, not labels of the 13 unoriented shell axes.
"""
from verify_roles import trace,half,X,C,check,product,permutations
from collections import Counter

def orbits():
    ops=[tuple(X.index(tuple(x[j]*s for j,s in zip(p,d))) for x in X)
         for p in permutations(range(3)) for d in product((-1,1),repeat=3)]
    result=Counter()
    for w in product((-1,0,1),repeat=10):
        if any(sum(X[i][k]*a for i,a in zip(half,w)) for k in range(3)):
            continue
        f=[0]*27
        for i,a in zip(half,w):
            f[i],f[26-i]=a,-a
        result[min(tuple(f[i] for i in g) for g in ops)]+=1
    return result

def main():
    from verify_kscsl import R,N,edges
    O=orbits()
    check(len(O)==16 and sum(O.values())==255)
    T={f:tuple(row[C] for row in trace(f,C)) for f in O}
    base=T[(0,)*27]
    counts=[len({t[:n] for t in T.values()}) for n in range(2,21,2)]
    check(counts==[1,1,1,1,1,11,11,15,16,16])
    energies={}
    for f,t in T.items():
        check(all(u==0 for u in t[::2]))
        n2,n3=[sum(a*a for i,a in enumerate(f) if R[i]==k) for k in (2,3)]
        S=sum(sum(f[j] for j in N[i])**2 for i in range(27) if R[i]==1)
        check(t[11]-base[11]==2520*S-12*n2)
        twice=sum((f[i]-f[j])**2 for i,j in edges)
        check(twice==4*n2+3*n3+S)
        check(twice%2==0)
        energies[f]=twice//2
    hist=Counter()
    for f,size in O.items():
        hist[energies[f]]+=size
    check(sorted(hist.items())==[(0,1),(12,10),(16,6),(18,24),(22,48),(24,16),(26,24),(28,12),(30,36),(34,48),(36,8),(44,6),(48,16)])
    print("Energy before probe, multiplicity:",sorted(hist.items()))
    for n in (11,13,15,17):
        groups={}
        for f,t in T.items():
            groups.setdefault(t[n],set()).add(energies[f])
        print(n,len(groups),'distinct responses, ambiguous energies:',
              sorted(sorted(E) for E in groups.values() if len(E)>1))
        if n==15:
            check(len(groups)==15 and all(len(E)==1 for E in groups.values()))
        if n==17:
            check(len(groups)==16)
    check(len({t[11] for t in T.values()})==11)
    pairs=[(t,u) for t in T.values() for u in T.values() if t[:17]==u[:17] and t[17]>u[17]]
    check(len(pairs)==1 and pairs[0][0][17]-pairs[0][1][17]==864)
    print("255 starts | 16 orbits |",len(set(energies.values())),"energy levels")

if __name__=="__main__":
    main()
