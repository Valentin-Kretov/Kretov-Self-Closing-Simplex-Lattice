"""K-SCSL · Таблица Кретова. Независимая проверка спектральных весов."""
import numpy as np

i = np.arange(27)
xyz = (i[:, None] // [1, 3, 9]) % 3 - 1
A = (np.abs(xyz[:, None] - xyz).sum(axis=2) == 1).astype(int)
D = A.sum(axis=1)
assert A.sum() == 108 and D[13] == 6
values, U = np.linalg.eigh(np.diag(D) - A)
levels = [0, 1, 2, 3, 4, 5, 6, 7, 9]
np.testing.assert_allclose(values, np.repeat(levels, [1,3,3,4,6,3,3,3,1]), atol=1e-12)
# 216 times the diagonal of each spectral projector, by shell.
reference = np.array([[8,8,8,8], [0,12,24,36], [0,0,18,54],
                      [48,36,24,39], [0,48,60,36], [0,0,36,27],
                      [96,48,18,6], [0,48,24,9], [64,16,4,1]])
W = np.array([(U[:, np.isclose(values, l)]**2).sum(axis=1) for l in levels])
h = (xyz**2).sum(axis=1)
np.testing.assert_allclose(W*216, reference[:, h], rtol=0, atol=1e-10)
np.testing.assert_allclose(W.sum(axis=0), 1)
np.testing.assert_allclose(W[-1]*216, 4**(3-h))
nu = np.linalg.eigvalsh(np.eye(27) - A/np.sqrt(np.outer(D,D)))
np.testing.assert_allclose(nu+nu[::-1], 2)
print("PASS: 243/243 weights, 27 nodes, 54 edges, mirror symmetry")
