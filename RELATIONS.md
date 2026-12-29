# K-SCSL · 26 relations

[Source table](https://github.com/Valentin-Kretov/Kretov-Self-Closing-Simplex-Lattice/blob/179e141f14b441dd401122fc508de1b2280360fb/README.md) · [TSV](relations.tsv) · `python -B verify_catalog.py`

Arithmetic targets in the author's model. The entries mix ratios, cosmological scales, hypotheses and one biological count. The expression 4³ counts codons. The assignment to 20 amino acids is supplied separately. Specify mass schemes, the electroweak convention, the Planck normalization and observational covariances before calculating residuals. The Λ row refers to a density ratio. The geometric cosmological constant has different dimensions.

| # | Quantity | Expression | Value |
|---|---|---|---|
| 1 | α⁻¹ | 128 + 9 + 27/750 | 137.036 |
| 2 | mp/me | 23870/13 | 1836.153846 |
| 3 | mn/mp | 727/726 | 1.001377410 |
| 4 | mμ/me | 207 − 6/26 | 206.7692308 |
| 5 | mτ/me | 27×128 + 21 + 6/26 | 3477.230769 |
| 6 | Koide Q | 2/3 | 0.6666666667 |
| 7 | Koide phase (rad) | 2/9 | 0.2222222222 |
| 8 | αs(MZ) | 17/144 | 0.1180555556 |
| 9 | sin²θW | 3/13 | 0.2307692308 |
| 10 | v/mp | 267 − 5 + 5/12 | 262.4166667 |
| 11 | mH/mZ | 11/8 | 1.375 |
| 12 | Vus | 9/40 | 0.225 |
| 13 | sin²θ₁₂ | 4/13 | 0.3076923077 |
| 14 | sin²θ₂₃ | 6/11 | 0.5454545455 |
| 15 | sin²θ₁₃ | 3/136 | 0.02205882353 |
| 16 | η | 6.4/27⁷ | 6.118340247e-10 |
| 17 | ρΛ in Planck units | 3⁻²⁵⁶ | 7.193807160e-123 |
| 18 | Cosmic fractions | (13,72,182)/267 | 0.04868913858, 0.2696629213, 0.6816479401 |
| 19 | H₀ CMB (km/s/Mpc) | 1820/27 | 67.40740741 |
| 20 | H₀ local (km/s/Mpc) | (1820/27)×(13/12) | 73.02469136 |
| 21 | ns | 247/256 | 0.96484375 |
| 22 | Genetic code | 4³ codons → 20 amino acids | 64, 20 |
| 23 | mW/mZ | 119/135 | 0.8814814815 |
| 24 | Proton radius factor | 25/24 | 1.041666667 |
| 25 | yt | 113/114 | 0.9912280702 |
| 26 | Lithium-7 factor | 27/9 | 3 |

θ₂₃ (first quadrant) for 6/11 = 47.607954285227066 degrees.


Primary 11D prediction · sin²θ₂₃ = 6/11 ≈ 0.545455 · θ₂₃ ≈ 47.61° (upper octant). M checks the ratio. Zeroth-order 3D cell without the 11D tower · 1/2 (45°). Rows 19–20 define a ratio of 13/12. Testing whether that ratio explains different measurements requires a likelihood for each data set. For the Koide comparison, `python -B research/vacuum_curvatures.py` returns Q ≈ 0.66666016 and phase ≈ 0.22223014 rad for the reference inputs.
