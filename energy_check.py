"""Fixed final time, published initial data. Run from K-SCSL root."""
from research.part_ii import KretovSimplexLattice
import math
previous = None
for steps in (1000,2000,5000):
    dt=10/steps
    e0,ef,drift=KretovSimplexLattice().integrate_phi6_dynamics(steps=steps,dt=dt)
    print(f'{steps=} {dt=} {e0=:.12g} {ef=:.12g} endpoint_relative_error={drift:.10g} score={100*(1-drift):.8f}%')
    measured = abs(ef-e0)/abs(e0)
    if not math.isfinite(measured) or not math.isclose(drift,measured,abs_tol=1e-14):
        raise ValueError('Inconsistent relative energy drift')
    if previous is not None and drift > previous*0.30:
        raise ValueError('Energy error did not converge under step halving')
    previous = drift
if previous > 2.1e-6:
    raise ValueError('Energy drift exceeds the regression limit at dt=0.002')
