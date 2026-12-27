"""Kretov PLEROMA-27 Ω | three-qutrit phase experiment. CPU, NumPy + PyTorch."""
import numpy as np
import torch
from pleroma27_omega import KretovPleroma27Omega

TAU = 2*np.pi
J = np.arange(3)
K = np.indices((3,)*3).sum(0) % 3


def law(phi):
    """Joint Fourier class (a+b+c) mod 3."""
    return ((1+2*np.cos(np.asarray(phi)[..., None]-TAU*J/3))/3)**2


def simulate(phi):
    """Apply three orthonormal Fourier transforms to the GHZ state."""
    state = np.zeros((3,)*3, complex)
    state[J,J,J] = np.exp(1j*phi*J)/np.sqrt(3)
    p = abs(np.fft.fftn(state, norm='ortho'))**2
    np.testing.assert_allclose(p, law(phi)[K]/9, atol=1e-14)
    for axis in range(3):
        np.testing.assert_allclose(p.sum(axis), 1/9, atol=1e-14)
    return p


def infer(seed, shots=81):
    """Posterior over 243 phase bins. Reprepare one copy per shot."""
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0, TAU)
    grid = TAU*np.arange(243)/243
    posterior = np.ones(243)/243
    for _ in range(shots):
        shift = np.angle(posterior @ np.exp(1j*grid)) + np.pi/6
        k = rng.choice(3, p=law(phi-shift))
        posterior *= law(grid-shift)[:, k]
        posterior /= posterior.sum()
    return abs(np.angle(posterior @ np.exp(1j*(grid-phi))))*360/TAU


def batch(seed, size, copies=243):
    """Two independent frequency records at each phase, separated by pi/3.
    Input consists only of sample contrasts at four reference angles.
    """
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0, TAU, (size, 27, 1))
    refs = np.arange(4)*np.pi/2

    def observe(angles):
        p = law(angles-refs)
        freq = np.array([rng.multinomial(copies, row) for row in
                         p.reshape(-1, 3)]).reshape(p.shape)/copies
        z = freq @ np.exp(1j*TAU*J/3)
        return torch.tensor(np.concatenate([z.real,z.imag], -1),dtype=torch.float32)
    return observe(phi), observe(phi+np.pi/3)


@torch.no_grad()
def benchmark(seed):
    model = KretovPleroma27Omega().eval()
    x, y = batch(seed+1000, 32)
    def mse(pred):
        return float((pred-y).square().mean())
    scores = [mse(torch.zeros_like(x)), mse(x), mse(model(x))]
    gram = torch.eye(8)*0.1
    cross = torch.zeros_like(gram)
    residual = torch.zeros_like(gram)
    for step in range(3):
        a, b = batch(seed+step, 16)
        model.online_resonator_step(a, b)
        features = a.flatten(0,1)
        gram += features.T @ features
        cross += features.T @ b.flatten(0,1)
        residual += features.T @ (b-model(a)).flatten(0,1)
        scores.append(mse(model(x)))
    scores.append(mse(x @ torch.linalg.solve(gram,cross)))
    scores.append(mse(model(x)+x @ torch.linalg.solve(gram,residual)))
    # Known-instrument baseline: isolate harmonic 1, reject harmonic -2.
    refs = torch.arange(4)*torch.pi/2
    z = torch.complex(x[..., :4], x[..., 4:])
    angle = torch.angle((z*torch.exp(1j*refs)).mean(-1, keepdim=True))
    delta = angle+torch.pi/3-refs
    forecast = (2*torch.exp(1j*delta)+torch.exp(-2j*delta))/3
    scores.append(mse(torch.cat((forecast.real,forecast.imag),dim=-1)))
    return scores


if __name__ == '__main__':
    torch.set_num_threads(1)
    for angle in TAU*np.arange(243)/243:
        simulate(angle)
    errors = [infer(i) for i in range(100)]
    print('FFT, all pair marginals PASS | median error (degrees)', np.median(errors))
    print('seed | zero | persistence | initial | update 1 | update 2 | update 3 | ridge | Omega+residual | known harmonics')
    results = []
    for seed in (27,127,227):
        row = benchmark(seed)
        results.append(row)
        print(seed, *map(lambda x: f'{x:.7f}', row))
    print('mean', np.mean(results, axis=0))
