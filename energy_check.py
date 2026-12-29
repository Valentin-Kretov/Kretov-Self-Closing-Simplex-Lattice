"""Fixed final time, published initial data. Run from K-SCSL root."""
from research.part_ii import KretovSimplexLattice
for steps in (1000,2000,5000):
    dt=10/steps
    e0,ef,drift=KretovSimplexLattice().integrate_phi6_dynamics(steps=steps,dt=dt)
    print(f'{steps=} {dt=} {e0=:.12g} {ef=:.12g} endpoint_relative_error={drift:.10g} score={100*(1-drift):.8f}%')
