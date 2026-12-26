# PLEROMA-27 (KP27)

**Kretov Pleroma-27 · Post-Transformer Symplectic Ternary Architecture**

[Valentin A. Kretov](https://orcid.org/0009-0008-8133-6169) · **v0.2** · [Single-file PyTorch implementation](pleroma27_core.py) · [K-SCSL theory](../README.en.md) · [Explore the cell in 3D](https://valentin-kretov.github.io/Kretov-Self-Closing-Simplex-Lattice/resonances/)

KP27 reconstructs a scalar signal from a noisy sequence. It maps every 27 samples to a cubic lattice, moves information along 54 edges and connects distant cells through their centers. A second-order field integrator advances the representation. All three learned dense channel maps use balanced ternary weights.

| Measured in v0.2 | Comparison | Scope |
|---|---|---|
| **0.131162 MSE** | 0.186418 for the Transformer and 0.177275 with the same sensor readout | Gaussian noise plus impulses, −3 dB, three seeds |
| **111.31 ms** | 1,102.55 ms for the Transformer, a **9.91×** latency ratio | 6,561 samples, CPU, batch 1, median of ten calls |
| **731 bytes** | 7,884 bytes for the Transformer, **10.79×** smaller | Packed learned values, scales and biases |

[Quick start](#quick-start) · [Architecture](#architecture) · [PyTorch integration](#pytorch-integration) · [Benchmark](#benchmark) · [Citation](#citation)

## Quick start

From the repository root, use Python 3.10+ and a compatible PyTorch 2.x build. The quick start runs on CPU and generates its own data.

```bash
python -m pip install "torch>=2.0" numpy
python pleroma27/pleroma27_core.py --test-only
python pleroma27/pleroma27_core.py
```

The first invocation checks the graph, all 243 spectral weights, ternary packing, gradients, hub locality and integrator reversibility. The second trains all three models and profiles the two main architectures. For a paired, three-seed run without timing subprocesses, use

```bash
python pleroma27/pleroma27_core.py --steps 360 --seeds 27 28 29 --no-profile
```

Use `--help` for the batch, signal length, stiffness schedule, noise, device and compiler options. CPU checks ran on PyTorch 2.0.1 and 2.16.0. The optional compilation test used `--compile --backend aot_eager --test-only` on 2.16.0.

## Architecture

### One cell, three slices, one gateway

```text
          z = -1              z = 0              z = +1
       0----1----2         9---10---11        18---19---20
       |    |    |         |    |    |         |    |    |
       3----4----5        12--[13]--14        21---22---23
       |    |    |         |    |    |         |    |    |
       6----7----8        15---16---17        24---25---26

   36 in-plane edges + 18 links between adjacent slices (i <-> i+9)

   26 peripheral sites <-- six ports --> [13] 0_inf
                                          |
                         channel triples  | P34
                                          v
             Pleroma {2,2,2,2}  /  centered 4-simplex in R^5
                                          |
                           pooled 4D state across cells
                                          |
                                 P43 = transpose(P34)
                                          v
                          return only to [13] in each cell
```

The index is $`13+x+3y+9z`$ for coordinates in $`\{-1,0,+1\}^3`$. Sites 4, 10, 12, 14, 16 and 22 are the ports. The other 20 peripheral sites split into 12 edge sites and eight corners. The graph has 48 peripheral edges and six center links.

The [mathematical formalization](../research/FORMALIZATION.md) separates three spectral quantities. The first positive eigenvalue of the combinatorial Laplacian is 1. The symmetric normalized gap is $`1-\sqrt{8/15}\approx0.269703257`$. The squared adjacent gap of the selected-port reduction is $`2/9`$. The [resonance table](../research/K-SCSL-Resonances.md) gives the nine levels and their node weights.

### Four mechanisms

**1. Balanced ternary channel maps.** For a full-precision training matrix, the forward codes and scale are

```math
\gamma=\max(\operatorname{mean}(|W|),\epsilon),\qquad
Q=\operatorname{round}(\operatorname{clip}(W/\gamma,-1,1)),\qquad
y=\gamma Qx+b.
```

A smooth straight-through derivative passes gradients to the master weights. Five base-3 digits fit in one byte because $`3^5=243`$. The alphabet costs $`\log_2 3\approx1.585`$ bits per trit, and byte packing costs 1.6 bits before padding. In evaluation, indexed sums over positive, negative and zero channels implement multiplication-free ternary dot products. The scalar rescaling, simplex projection and field dynamics use floating point.

**2. Local graph and global Pleroma gateway.** The local operator sums neighbor differences. A learned Cayley rotation and a Helmert basis give a five-by-three isometry for each channel triple. The simplex lives in the four-dimensional zero-sum subspace of five vertex coordinates. A uniform vertex input has zero contrast. The gateway mixes the pooled state and cell deviations, then injects its result exclusively at index 13.

Every complete group of 27 centers forms the next level. For lengths 729, 2,187 and 6,561 the hierarchy ends with 1, 3 and 9 roots. There are no synthetic tokens. At fixed width and integration depth, **O(N) + O(1)** describes linear graph processing, pooling and broadcast plus a constant-size pooled mixer. The total cost is linear in sequence length.

**3. Sixth-degree attractor.** Each channel has a learned positive stiffness. Before the reversible rollout the encoder relaxes once toward the three wells.

```math
V(x)=\tfrac12\mu^2x^2(x^2-1)^2,\quad
x'=x-\alpha\mu^2x(x^2-1)(3x^2-1).
```

The wells are at −1, 0 and +1. The barrier height is $`2\mu^2/27`$ at $`|x|=1/\sqrt3`$. A half-cosine ramp raises the multiplier on learned stiffness from 0.25 to 1 over the first 126 updates. Stiffness stays fixed inside each trajectory.

**4. Symplectic Velocity-Verlet.** The graph, reciprocal channel springs and gateway form a symmetric operator K. The field force is $`F(x)=-Kx-V'(x)`$. Each step performs two half-kicks and one drift.

```math
p_{1/2}=p+\tfrac h2 F(x),\qquad
x'=x+h p_{1/2},\qquad
p'=p_{1/2}+\tfrac h2 F(x').
```

The monitor tracks kinetic, interaction and potential energy from the post-relaxation state. In the 128-step diagnostic at step size 0.05, maximum relative drift was 0.002502. In the fixed-duration convergence check, halving the step reduced drift from 0.006293 to 0.001574.

## PyTorch integration

Run this example from the repository root. The router returns the interaction term Kx. The complete model returns one reconstructed value per sample. Channel widths must be divisible by three and sequence lengths by 27.

```python
import torch
from pleroma27.pleroma27_core import (
    KretovPleroma27, PleromaAttentionBlock, packed_copy, signals,
)

torch.manual_seed(27)
router = PleromaAttentionBlock(channels=24)
field = torch.randn(2, 729, 24)
interaction = router(field)
assert interaction.shape == field.shape

model = KretovPleroma27(features=5, channels=24, steps=6, dt=0.14)
batch = signals(batch=2, n=729, seed=27, snr=-3.0)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
optimizer.zero_grad(set_to_none=True)
loss = torch.nn.functional.mse_loss(model(batch.noisy), batch.target)
loss.backward()
optimizer.step()

deployed = packed_copy(model)
with torch.inference_mode():
    prediction = deployed(batch.noisy)
    energy = deployed.energy_trace(batch.noisy)
assert prediction.shape == (2, 729, 1)
assert energy.shape == (2, 7)  # initial energy plus six steps
```

The first feature is the observation. The example uses two sine/cosine position pairs for the other four features. The sample order fixes the cell geometry. The sensor readout uses adjacent samples on both sides, so this is a bidirectional reconstruction model. Use the original model for training and create the packed copy after fitting.

## Benchmark

### Protocol

Linux CPU, one thread, PyTorch 2.16.0+cpu, eager mode. Each model trains for 360 AdamW updates with batch size 2, weight decay 0.01, gradient norm limit 1 and a cosine learning rate from 0.003 to 0.00006. Each seed has 16 held-out signals of length 729. Models use identical batches and final checkpoints. The reference is a two-layer, two-head Transformer encoder with GELU, LayerNorm and zero dropout.

The generator combines chirps, phase modulation, saturating harmonics and transient pulses. Training rotates evenly through clean signals, Gaussian plus impulsive noise at −3 dB, antipodal port noise at −6 dB and bursts of antipodal noise at −6 dB. SNR is measured over the entire sequence. Each burst covers a contiguous run of cells per axis. The first two commands below reproduce the accuracy and timing protocols separately.

```bash
python pleroma27/pleroma27_core.py --steps 360 --seeds 27 28 29 --no-profile
python pleroma27/pleroma27_core.py --steps 360 --seeds 27 --lengths 729 2187 6561 --profile-batch 1 --warmup 2 --repeats 10
```

### Reconstruction error

Mean MSE ± sample standard deviation over seeds 27, 28 and 29. Lower is better. **TF+ports** uses the same port projection and learned readout as KP27, with the Transformer as its core.

| Model | Clean | Mixed | Antipodal | Burst |
| --- | ---: | ---: | ---: | ---: |
| KP27 | 0.000166 ± 0.000033 | 0.131162 ± 0.003225 | 0.000166 ± 0.000033 | 0.000166 ± 0.000033 |
| Transformer | 0.005001 ± 0.001082 | 0.186418 ± 0.003880 | 0.119801 ± 0.003393 | 0.021975 ± 0.001788 |
| TF+ports | 0.000072 ± 0.000014 | 0.177275 ± 0.005246 | 0.000072 ± 0.000014 | 0.000072 ± 0.000014 |

<details>
<summary>All nine runs, port errors and Hamiltonian drift</summary>

Port MSE covers the six ports. Hub Δ² is the mean squared change in hub output between paired noisy and clean inputs. Drift is the maximum absolute relative energy change on antipodal inputs.

| Seed | Model | Clean | Mixed | Antipodal | Burst | Port MSE | Hub Δ² | Drift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 27 | KP27 | 0.000180 | 0.133248 | 0.000180 | 0.000180 | 0.000360 | 4.551e-16 | 1.777e-02 |
| 27 | Transformer | 0.005233 | 0.188903 | 0.115892 | 0.020419 | 0.496822 | 1.234e-03 | n/a |
| 27 | TF+ports | 0.000082 | 0.180056 | 0.000082 | 0.000082 | 0.000209 | 1.929e-16 | n/a |
| 28 | KP27 | 0.000129 | 0.127447 | 0.000129 | 0.000129 | 0.000277 | 3.388e-16 | 2.166e-02 |
| 28 | Transformer | 0.003822 | 0.188404 | 0.121989 | 0.023928 | 0.497021 | 1.154e-02 | n/a |
| 28 | TF+ports | 0.000056 | 0.180544 | 0.000056 | 0.000056 | 0.000164 | 1.186e-16 | n/a |
| 29 | KP27 | 0.000190 | 0.132790 | 0.000190 | 0.000190 | 0.000328 | 4.441e-16 | 6.664e-03 |
| 29 | Transformer | 0.005948 | 0.181947 | 0.121522 | 0.021577 | 0.524330 | 2.494e-04 | n/a |
| 29 | TF+ports | 0.000079 | 0.171224 | 0.000079 | 0.000079 | 0.000193 | 1.038e-16 | n/a |

</details>

For the antipodal task the ratio of the two rounded mean MSEs is approximately **722×** (0.119801 / 0.000166). That ratio compares complete pipelines. TF+ports achieved the lowest error on clean and paired-port inputs. KP27 achieved the lowest error on mixed noise, including against TF+ports.

### Why antipodal noise cancels

At a port, subtract the mean of its immediate non-port neighbors to form a residual. The readout removes half the difference between the two opposite residuals. An additive pair (+a, −a) cancels exactly because it leaves the interpolation sites unchanged. The projection can also remove genuine odd signal. Its learned gate uses local curvature to blend the filtered measurement and the model estimate.

The following interventions use the same seed-27 checkpoint without retraining. The projection-only row bypasses the neural core entirely.

| Antipodal input at −6 dB | MSE |
|---|---:|
| Port projection alone | 0.0000261 |
| Full KP27 | 0.000180 |
| Disable port projection | 0.1301180 |
| Disable the sixth-degree potential | 0.0001723 |
| Disable the gateway | 0.0001768 |

The projection accounts for most of the paired-noise rejection. Neither disabling the potential nor disabling the gateway increased MSE in this particular intervention. The independent graph test also checks the vanishing center response to a purely odd initial field.

### Context scaling

Seed 27, inference batch 1, two warm-ups and ten timed calls per length. Each measurement uses a fresh CPU process. Peak RSS includes the Python runtime and allocator, sampled every millisecond. Timings depend on hardware, kernel selection and host load.

| Model | Length | Roots | p50 ms | p95 ms | Peak MiB | p50 vs 729 | µs/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KP27 | 729 | 1 | 11.29 | 11.46 | 322.14 | 1.00x | 15.484 |
| KP27 | 2187 | 3 | 40.83 | 42.95 | 326.12 | 3.62x | 18.669 |
| KP27 | 6561 | 9 | 111.31 | 128.76 | 336.34 | 9.86x | 16.966 |
| Transformer | 729 | - | 7.35 | 9.45 | 323.75 | 1.00x | 10.083 |
| Transformer | 2187 | - | 138.49 | 332.49 | 356.97 | 18.84x | 63.326 |
| Transformer | 6561 | - | 1102.55 | 1741.19 | 649.11 | 149.99x | 168.046 |

The Transformer was faster at 729 samples. From 729 to 6,561 samples, median latency grew 9.86× for KP27 and 149.99× for this Transformer run. The analytical scaling comparison is linear graph work versus quadratic dense attention at fixed width and depth.

### Model footprint

| Model | Parameters | Trits | Alphabet bits | Bits/parameter | Weights kB | State kB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| KP27 | 1958 | 1872 | 1.58496 | 2.987 | 0.731 | 12.477 |
| Transformer | 1971 | 0 | FP32 | 32.000 | 7.884 | 7.884 |
| TF+ports | 1973 | 0 | FP32 | 32.000 | 7.892 | 7.919 |

One kB is 1,000 bytes. KP27 stores 1,872 trits in three matrices. Their packed payload takes 375 bytes including padding. Three FP32 scales add 12 bytes and 86 remaining FP32 parameters add 344 bytes. **375 + 12 + 344 = 731 bytes**. Fixed graph and model buffers bring the full tensor state to 12,477 bytes, larger than the Transformer state. State sizes exclude serialization headers, optimizer state and activations.

## Citation

[Valentin A. Kretov · ORCID 0009-0008-8133-6169](https://orcid.org/0009-0008-8133-6169) · [Kretov Self-Closing Simplex Lattice](../README.md) · [Mathematical formalization](../research/FORMALIZATION.md)

```bibtex
@software{kretov_pleroma27_v02,
  author  = {Kretov, Valentin A.},
  title   = {{PLEROMA-27 (KP27)}: Post-Transformer Symplectic Ternary Architecture},
  version = {0.2},
  year    = {2026},
  url     = {https://github.com/Valentin-Kretov/Kretov-Self-Closing-Simplex-Lattice/tree/main/pleroma27},
  orcid   = {0009-0008-8133-6169},
  note    = {K-SCSL. Author ORCID: https://orcid.org/0009-0008-8133-6169}
}
```
