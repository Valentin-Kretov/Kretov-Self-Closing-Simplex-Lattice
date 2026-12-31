# K-SCSL • Valentin Kretov’s Theory of Everything

**Research audit · 31.12.2026** · Valentin Alexandrovich Kretov · [Русский](https://valentin-kretov.github.io/Kretov-Self-Closing-Simplex-Lattice/audit-ru.html) · [Part I · Ternary geometry](https://valentin-kretov.github.io/Kretov-Matrix-3.0/audit-en.html)

## How does a lattice carry waves and hold charge?

Two experiments use the same graph. In one, an observer sends a weak impulse and measures its propagation. In the other, the observer fixes the total charge and searches for a local energy minimum near the starting state. The first experiment reveals a long-range 1/r response in the inverse phase operator. In the second, **98.672322% of the charge** lies in the central 27 cells of a 21³ array.

## 07 · Equations of the Kretov Self-Closing Simplex Lattice

The local core of Valentin Alexandrovich Kretov’s Theory of Everything is Kretov Matrix 3.0. Thirteen antipodal pairs surround a shared center 0∞. For continuous dynamics on ternary addresses, each cell carries a spatial field ψ and four internal coordinates q. Nine links connect each face to its neighbor. In units c₀=μ=1 the equations are

> ψ̈ + Lψ + f(∣ψ∣²)ψ + Gq = 0  

> q̈ + Ω²q + Gᵀψ = 0  

> f(s) = (s−1)(3s−1),   G = (gcwᵀ + bX/√18)T.

X contains 27 addresses, c selects the center, w=(1,3,9)ᵀ/√91 and TTᵀ=I₃. Reference parameters are g=0.3, b=0.2 and Ω²=3. The three components Tq participate in the exchange. The fourth, along ker T, oscillates independently with energy 3A²/2 when released from rest at amplitude A. Common phase symmetry conserves Q=Im(ψ†ψ̇+q†q̇), summed over the array. [Equations and normalization](https://github.com/Valentin-Kretov/Kretov-Self-Closing-Simplex-Lattice/blob/main/research/FORMALIZATION.md).

## 08 · Current with a zero central reading

For an open cell with G=0 take ψ=√s (x+iεy) exp(iωt), ε=±1. Both nonzero densities must share a frequency. Then f(s)=f(2s) gives s=4/9. Each of three layers forms a closed loop of eight edges. Current flows on 24 links and vanishes on 30. Reversing ε reverses current and preserves Q=16ω. Time reversal flips Q. With both couplings on, the cross term gb returns a signal to the center. [Derivation](https://github.com/Valentin-Kretov/Kretov-Self-Closing-Simplex-Lattice/blob/main/research/CIRCULATION.md) · [Joint rotation](https://github.com/Valentin-Kretov/Kretov-Self-Closing-Simplex-Lattice/blob/main/research/ROTATION.md).

On a periodic section every edge belongs to two boundaries with opposite signs. For unambiguous principal phase differences the net winding vanishes. In the two-ring test on 36³ sites the sum of absolute windings starts at 56. From t=12 through 18 it vanishes at every sampled time in four runs. [Ring protocol](https://github.com/Valentin-Kretov/Kretov-Self-Closing-Simplex-Lattice/blob/main/research/PHASE_SIGNAL.md).

## 09 · Phase inertia and effective mass

At σ²=11/16 let a denote the joint amplitude, H the radial Hessian in the rotating frame and q₀=σaᵀa/27 the charge per site. Differentiating the stationary equation gives H da/dσ=2σa. For invertible H, combining this result with radial elimination in the wave equation gives

> **χ = dq₀/dσ = (aᵀa + 4σ²aᵀH⁻¹a)/27,   vₙ²χ = nᵀKn.**

The Hessian gives χ=1.6452012521405. Differencing charges at a step of 10⁻⁵ gives 1.6452012521428. Principal speeds are 0.866688, 0.866731 and 0.866731. For band 33 at frequency 3.39284643 the inverse dispersion curvature gives effective masses 2.720947, 2.720405 and 2.720346 in model units. Their relative spread is 0.0221%. These values characterize a narrow wave packet moving on the rotating background.

## 10 · Range of phase and amplitude response

On link ij the phase curvature of energy is Re(ψᵢ*ψⱼ). Along x, varying σ² gives derivatives of +0.276069 for stiffness, +0.669127 for inertia and −0.079454 for speed. The ratio K/χ sets the sign of the slowdown. This is a measurable mechanism of refraction in the model.

For a local charge impulse j, each nonzero spatial mode of the phase integrated with weight exp(−εt) tends to P⁻¹j as ε→0⁺, with P the phase Hessian. The spatial mean is removed on the torus. An independent static check uses a compensated external source. In the nearly isotropic approximation the 1/r coefficient in cell units is 1/(12πKmean). A factor of three comes from the center spacing.

| Array | A(3,4) | A(4,5) | A(5,6) |
| --- | --- | --- | --- |
| 15³ | 0.02031464 | 0.01848249 | 0.01521486 |
| 21³ | 0.02117989 | 0.02056214 | 0.01958607 |
| 45³ | 0.02158000 | 0.02146705 | 0.02135665 |

A(r,r+1)=r(r+1)[θ(r)−θ(r+1)]. The estimate 0.02146326 differs from the 45³ result at radii 4 and 5 by about 0.018%.

Across a closed surface the integrated outward current equals Q(0)−Q(T) inside. When charge returns, the period-averaged flux vanishes. The two-mode beat experiment covers six windows of length 12.34654. This distinguishes the integrated 1/r response from steady flux. Static radial response on 15³ at distances 1, 2 and 3 is 3.740·10⁻⁴, 1.596·10⁻⁷ and 7.713·10⁻¹¹ of the central value.

With d=Ω²−σ² one principal stiffness approaches zero near the direction w. The threshold is 0.0545863931 at fixed Ω²=3 and 0.0547713906 at fixed σ²=11/16. Balancing the k² and k⁴ terms defines a crossover length ξφ. On the first branch, at offsets 10⁻⁴, 10⁻⁵ and 10⁻⁶ above threshold it spans 3.221, 10.124 and 31.994 cells, consistent with exponent −1/2. The radial response length along z remains near 0.136 cells.

## 11 · From a single cell to 729 sites

For an initial field Xa at rest in one cell, exterior kinetic energy starts at 21St². Axes, edges and corners contribute in the ratio 1∶8∶12. The inner product across facing surfaces is 6a†b−15aᵢ* bᵢ. Equal polarizations give −9S longitudinally and +6S transversely. A set of 82 runs tested rest, impulse and rotation around both orientation thresholds.

In a 3³ block of 27 cells take the same S on all 26 outer cells and zero perturbation outside. Each exposed face contributes 6S+3∣aᵢ∣². The t² coefficient of exterior perturbation kinetic energy is at least (6·6+12·12+8·21)S/2=174S. This exact bound for a truncated profile motivates allowing a nonzero tail.

In the 59-run series, a rotating-background pair at R=4 and t=10 gives separation shifts of −0.530853 and −0.436540 relative to independent controls. Their half-sum −0.483697 and half-difference −0.047156 separate the even and odd responses under reversal of the initial perturbation. Separation here uses moments of squared field deviations. The localized-pair test below uses energy.

## 12 · Localized charge and an energy bound

With a zero far-field background set x=(a,Tq) and N=xᵀx. At fixed Q the Cauchy inequality gives minimum kinetic energy Q²/(2N), attained at velocity iωx with ω=Q/N. We seek a local minimum of E_Q=V(x)+Q²/(2N) without a wall around the block. The test charge is Q=27√(11/16). The solver determines frequency and profile together.

| Cells | ω | E/Q | Charge in block, % |
| --- | --- | --- | --- |
| 9³ | 0.809132022 | 0.993472177 | 98.672030 |
| 11³ | 0.809131431 | 0.993472296 | 98.672313 |
| 15³ | 0.809131410 | 0.993472299 | 98.672322 |
| 21³ | 0.809131410 | 0.993472299 | 98.672322 |

On 21³ the energy is 22.2410802738 and charge is 22.3872173349. Independent substitution into both equations gives a maximum residual below 1.1·10⁻¹². On 9³ and 11³ the lowest fixed-charge radial eigenvalues are 0.02750154 and 0.02750233. The zero phase mode represents common rotation. A ±1% amplitude perturbation at fixed Q was followed to t=100.

**Why energy per charge matters.** Split each cell into a=α1/√27+u with zero-sum u. Internal bonds contribute at least ‖u‖² and external bonds add a nonnegative term. At λ=0.997, using ‖U‖²=0.13 and weighted Cauchy gives

> ‖Uᵀa‖² ≤ [0.09/(27·0.003)+0.13/1.003] [0.003∣α∣²+1.003‖u‖²].

The first bracket is below 3−λ=2.003. The Schur complement after eliminating internal coordinates is positive. Linear waves about zero therefore satisfy E ≥ √0.997 ∣Q∣. The computed profile has **E/Q=0.993472299 < √0.997**. Energy and charge conservation exclude complete decay of this state into those linear waves alone.

## 13 · Two profiles at the same total charge

On 21³ two profiles are superposed at relative phase 0 or π. A common frequency fixes the total charge at 2Q. The table gives the preparation energy ΔE=E₂Q−2E_Q before relaxation.

| R | ΔE(0) | ΔE(π) |
| --- | --- | --- |
| 6 | −2.58290 × 10⁻⁴ | +2.58777 × 10⁻⁴ |
| 8 | −5.90457 × 10⁻⁶ | +5.90508 × 10⁻⁶ |
| 10 | −1.66671 × 10⁻⁷ | +1.66672 × 10⁻⁷ |

Shifting phase by π reverses the leading term while preserving charge. Increasing separation from 6 to 10 cells reduces its magnitude more than a thousandfold. In the dynamical control at t=12, co-rotation at zero phase difference gives shifts of −2.90·10⁻⁴, −6.48·10⁻⁶ and −1.31·10⁻⁷ in twice the first absolute energy moment. This experiment distinguishes phase sensitivity of a localized pair from the long-range integrated response in Section 10.

## 14 · From spectral weights to particle relations

In the three-channel experiment write positive amplitudes as rᵢ=√mᵢ. The squared projection on the common axis is (Σrᵢ)²/3. Equal energies in the common and contrast components double that value in the full squared norm. This yields the Koide ratio Σmᵢ/(Σ√mᵢ)²=2/3. The central operator gives a phase of 2A/9 for pulse area A. Unit area gives 2/9 radians. This protocol yields mass ratios 206.770316 and 3477.472837. The catalog below separately lists the author’s rational formulas. [Koide flow](https://github.com/Valentin-Kretov/Kretov-Self-Closing-Simplex-Lattice/blob/main/research/KOIDE_FLOW.md) · [Mass operator](https://github.com/Valentin-Kretov/Kretov-Self-Closing-Simplex-Lattice/blob/main/research/MASS_OPERATOR.md).

In the 5 → 4 → 3 circuit the traces of WWᵀ and WᵀW agree. For nonzero coupling their averages over 750 and 27 addresses have ratio 27/750=9/250. Under equal address weighting this supplies the fractional part of the author’s expression 128+9+9/250=137.036. In the Albert algebra test two embeddings of the same field give determinants 0 and 1/(2√2). The embedding thus forms part of the specification of the cubic operator. [Check](https://github.com/Valentin-Kretov/Kretov-Self-Closing-Simplex-Lattice/blob/main/research/verify_albert.py).

## 15 · Catalog of 26 relations

These are the author’s proposed correspondences for physical quantities and structural counts. Exact arithmetic reproduces the expressions. Physical predictions are tested against the corresponding observables. [Source table](https://github.com/Valentin-Kretov/Kretov-Self-Closing-Simplex-Lattice/blob/main/relations.tsv) · [Rational arithmetic](https://github.com/Valentin-Kretov/Kretov-Self-Closing-Simplex-Lattice/blob/main/verify_catalog.py).

| № | Quantity | Symbol | Expression |
| --- | --- | --- | --- |
| 1 | Inverse fine-structure constant | α⁻¹ | 128 + 9 + 27/750 |
| 2 | Proton / electron | mp/me | 23870/13 |
| 3 | Neutron / proton | mn/mp | 727/726 |
| 4 | Muon / electron | mμ/me | 207 − 6/26 |
| 5 | Tau / electron | mτ/me | 27×128 + 21 + 6/26 |
| 6 | Koide ratio | Koide Q | 2/3 |
| 7 | Koide phase (rad) | — | 2/9 |
| 8 | Strong coupling | αs(MZ) | 17/144 |
| 9 | Weak mixing | sin²θW | 3/13 |
| 10 | Higgs scale / proton mass | v/mp | 267 − 5 + 5/12 |
| 11 | Higgs / Z | mH/mZ | 11/8 |
| 12 | Quark mixing | Vus | 9/40 |
| 13 | Solar angle | sin²θ₁₂ | 4/13 |
| 14 | Atmospheric angle | sin²θ₂₃ | 6/11 |
| 15 | Reactor angle | sin²θ₁₃ | 3/136 |
| 16 | Baryon asymmetry | η | 6.4/27⁷ |
| 17 | Vacuum density | — | 3⁻²⁵⁶ |
| 18 | Cosmic fractions | — | (13,72,182)/267 |
| 19 | CMB Hubble constant | H₀ CMB (km/s/Mpc) | 1820/27 |
| 20 | Local Hubble constant | H₀ local (km/s/Mpc) | (1820/27)×(13/12) |
| 21 | Spectral index | ns | 247/256 |
| 22 | Genetic code | — | 4³ codons → 20 amino acids |
| 23 | W / Z | mW/mZ | 119/135 |
| 24 | Proton radius factor | — | 25/24 |
| 25 | Top Yukawa coupling | yt | 113/114 |
| 26 | Lithium-7 factor | — | 27/9 |

The two Hubble constant estimates are 67.407407… and 73.024691… km/s/Mpc. Their exact ratio is 13/12. The three cosmic fractions sum to unity because 13+72+182=267. The proposed vacuum density in Planck units is 3⁻²⁵⁶.

## 16 · Eight experimental predictions and test programs

| Field | Prediction or mechanism | Measurement |
| --- | --- | --- |
| Neutrinos | Normal ordering. Masses 0.36 + 8.62 + 50.15 = 59.13 meV | Oscillation ordering and an independent mass sum |
| Mixing | 11D sin²θ₂₃=6/11, θ₂₃≈47.608°. 3D baseline 45° | Octant discrimination |
| CP symmetry | δ_PMNS=188.4° ± 3.0° | Circular interval under the same phase convention |
| Matter content | Three fermion generations, no fourth sequential family or local WIMP. Nonlocal E₆ ⊂ E₈ sector | Collider and direct detection tests by mass and coupling |
| Muon | Port fraction 6/26 in the g−2 mechanism | Compare aμ=(g−2)/2 with a specified reference calculation |
| Photons | CMB polarization structure at 60° and 90°. Dispersion above 10¹⁹ eV | Separate angular statistics and energy-dependent delay tests |
| Early galaxies | Rapid massive galaxy assembly on an E₆ structure | Number density with JWST selection by mass and redshift |
| Quantum coherence | Longer central qubit T₂ in Γ₂₇ with opposite-mode compensation | 27 qubits under matched noise |

## 17 · Ternary computing

The application layer uses the same three symbols. Five trits give 3⁵=243 combinations that fit in a byte. [PLEROMA-27 Ω](https://github.com/Valentin-Kretov/Kretov-Matrix-3.0/blob/main/pleroma/README.md) uses this representation for lookup-table dot products. In the [three-qutrit experiment](https://github.com/Valentin-Kretov/Kretov-Self-Closing-Simplex-Lattice/blob/main/pleroma27/README.md) uniform pairwise distributions coexist with a detectable joint phase. On a grid of 243 angles with 81 shots, the median circular error over 100 simulations was 2.66°. Both experiments measure what information a chosen representation preserves.

## Proofs, data and reproduction

Project audit dated 31 December 2026. Model author — Valentin Alexandrovich Kretov. Formulas, numerical experiments and predictions include their test conditions. Use Python 3.11+, NumPy 2, SciPy and SymPy. Run commands from the corresponding repository root.

```sh
python -B verify.py
python -B verify_catalog.py
python -B energy_check.py
python -B research/verify_rotation.py
python -B research/verify_phase_signal.py
python -B audit/KSCSL_modes.py
python -B audit/check_profile.py
```

- [KSCSL_beats.zip](https://github.com/Valentin-Kretov/Kretov-Self-Closing-Simplex-Lattice/raw/main/audit/KSCSL_beats.zip) · Beats and charge balance
- [KSCSL_core_tail.zip](https://github.com/Valentin-Kretov/Kretov-Self-Closing-Simplex-Lattice/raw/main/audit/KSCSL_core_tail.zip) · Four profiles, stability and interaction
- [KSCSL_critical.zip](https://github.com/Valentin-Kretov/Kretov-Self-Closing-Simplex-Lattice/raw/main/audit/KSCSL_critical.zip) · Critical branches and response lengths
- [KSCSL_frequency_15.zip](https://github.com/Valentin-Kretov/Kretov-Self-Closing-Simplex-Lattice/raw/main/audit/KSCSL_frequency_15.zip) · Impulse and Green function, 15³…45³
- [KSCSL_meta729.zip](https://github.com/Valentin-Kretov/Kretov-Self-Closing-Simplex-Lattice/raw/main/audit/KSCSL_meta729.zip) · 59 runs, C++17 source and trajectories
- [KSCSL_mobility.zip](https://github.com/Valentin-Kretov/Kretov-Self-Closing-Simplex-Lattice/raw/main/audit/KSCSL_mobility.zip) · 82 runs and intercell transport
- [KSCSL_packet.zip](https://github.com/Valentin-Kretov/Kretov-Self-Closing-Simplex-Lattice/raw/main/audit/KSCSL_packet.zip) · Wave packet and corrected radial calculation

[SHA-256](https://github.com/Valentin-Kretov/Kretov-Self-Closing-Simplex-Lattice/blob/main/audit/SHA256SUMS) · [GitHub](https://github.com/Valentin-Kretov/Kretov-Self-Closing-Simplex-Lattice/tree/main/audit) · [ORCID](https://orcid.org/0009-0008-8133-6169)

Original research archives · [Matrix 3.0](https://doi.org/10.5281/zenodo.24959836) · [K-SCSL](https://doi.org/10.5281/zenodo.25661656)

[Part I · Ternary geometry](https://valentin-kretov.github.io/Kretov-Matrix-3.0/audit-en.html)
