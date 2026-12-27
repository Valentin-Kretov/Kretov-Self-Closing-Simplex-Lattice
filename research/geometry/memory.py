"""Sections 24–25. Exact certificates for all input fields over F_3."""
import numpy as np
from kscsl26 import E, J, O, X, P, Z, matrix, require


def power(a, n):
    b = np.eye(len(a), dtype=np.int64)
    for _ in range(n):
        b = b @ a % 3
    return b


def check():
    for twist in (False, True):
        a = matrix((Z, P[1], P[4]), twisted=twist)
        k = 5 if twist else 3
        counts = [int(np.count_nonzero(power(a,n)[:,0])) for n in range(6)]
        require(counts == ([1,6,22,24,27,0] if twist else [1,6,18,0,0,0]), "impulse")
        require(np.any(power(a,k-1)) and not np.any(power(a,k)), "nilpotence")
        if twist:
            require(np.array_equal(power(a,4), J), "uniform fourth step")
        b = (2*E + a) % 3
        t = np.block([[b,-E],[E,O]]) % 3
        inv = np.block([[O,E],[-E,b]]) % 3
        eye = power(t,0)
        require(np.array_equal(t @ inv % 3,eye), "inverse")
        order = 27 if twist else 9
        require(np.array_equal(power(t,order),eye) and
                np.any(power(t,order//3) != eye), "minimal order")
        print("twist",twist,"nilpotence",k,"order",order,"PASS")
        if twist:
            require(np.array_equal(power(t,8)[:27,:27], J), "step eight")
            for n in range(6):
                print(n, (power(a,n)[:,0] != 0).sum(), X[0])
if __name__ == "__main__":
    check()
