import itertools
from fractions import Fraction
import numpy as np

class KretovSimplexLattice:
  """Вычислительный стенд Самозамкнутой Симплексной Решетки Кретова (K-SCSL)."""

  def __init__(self):
    self.coords = list(itertools.product([-1, 0, 1], repeat=3))
    self.n_nodes = len(self.coords)  # 27 узлов
    self.center_idx = self.coords.index((0, 0, 0))  # Индекс 13 (0_inf)
    self.adj, self.deg, self.laplacian = self._build_3d_graph()

  def _build_3d_graph(self):
    adj = np.zeros((self.n_nodes, self.n_nodes), dtype=float)
    for i, u in enumerate(self.coords):
      for j, v in enumerate(self.coords):
        if sum(abs(a - b) for a, b in zip(u, v)) == 1:
          adj[i, j] = 1.0
    deg = np.diag(adj.sum(axis=1))
    lap = deg - adj
    return adj, deg, lap

  def analyze_3d_spectrum(self):
    """1. Спектральный анализ L_27 и нормированного Лапласиана L_norm."""
    evals = np.round(np.linalg.eigvalsh(self.laplacian), 6)
    unique_evals, counts = np.unique(evals, return_counts=True)

    d_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(self.deg)))
    l_norm = d_inv_sqrt @ self.laplacian @ d_inv_sqrt
    norm_evals = np.unique(np.round(np.linalg.eigvalsh(l_norm), 4))

    return dict(zip(unique_evals, counts)), norm_evals

  def simulate_pleroma_projection(self, perturbation=0.0):
    """2. Проекция 4D-подсистемы {2,2,2,2} (4-симплекс) в 3D через P_{4->3}."""
    s4 = np.zeros((5, 4))
    for i in range(4):
      s4[i, i] = 1.0
    s4[4, :] = (1.0 - np.sqrt(5.0)) / 4.0
    s4 -= s4.mean(axis=0)  # Центрирование в начале координат

    # Состояние 4D-подсистемы (при perturbation=0 идеальный баланс)
    state_4d = np.array(
        [2.0 + perturbation, 2.0 - perturbation, 2.0, 2.0, 2.0]
    )
    net_4d = state_4d @ s4

    # Оператор редукции R^4 -> R^3
    p_4to3 = np.eye(3, 4)
    net_3d = p_4to3 @ net_4d
    return np.linalg.norm(net_4d), np.round(net_3d, 6)

  def build_simplex_tower(self):
    """3. Расчет Башни Симплексов от D=3 до замыкания D=26+0 (27)."""
    floors = [3, 4, 5, 8, 11, 26]
    tower_data = []
    for d in floors:
      v = d + 1
      e = d * (d + 1) // 2
      spanning_trees = v ** (d - 1)  # Теорема Кирхгофа для K_{D+1}
      visibility_ratio = Fraction(6, e)  # Доля 3D-каналов (E_3 = 6)
      tower_data.append({
          "D": d,
          "vertices": v,
          "edges": e,
          "spanning_trees": spanning_trees,
          "visibility": visibility_ratio,
      })
    return tower_data

  def integrate_phi6_dynamics(self, steps=1000, dt=0.01, c0=1.0, mu=1.0):
    """4. Симплектическое интегрирование (схема Верле) лагранжиана phi^6

    на 27 узлах с проверкой закона сохранения полной энергии.
    """
    psi = np.zeros(self.n_nodes)
    vel = np.zeros(self.n_nodes)
    # Начальный импульс в центральном узле 0_inf (индекс 13)
    psi[self.center_idx] = 0.5

    def force(x):
      grad_term = -(c0**2) * (self.laplacian @ x)
      pot_deriv = (mu**2) * x * (x**2 - 1.0) * (3.0 * x**2 - 1.0)
      return grad_term - pot_deriv

    def total_energy(x, v):
      t_kin = 0.5 * np.sum(v**2)
      v_lap = 0.5 * (c0**2) * (x @ self.laplacian @ x)
      v_pot = 0.5 * (mu**2) * np.sum((x**2) * ((x**2 - 1.0) ** 2))
      return t_kin + v_lap + v_pot

    e_initial = total_energy(psi, vel)
    acc = force(psi)

    for _ in range(steps):
      psi_new = psi + vel * dt + 0.5 * acc * (dt**2)
      acc_new = force(psi_new)
      vel_new = vel + 0.5 * (acc + acc_new) * dt
      psi, vel, acc = psi_new, vel_new, acc_new

    e_final = total_energy(psi, vel)
    rel_error = abs(e_final - e_initial) / e_initial
    return e_initial, e_final, rel_error

if __name__ == "__main__":
  model = KretovSimplexLattice()

  spec, norm_spec = model.analyze_3d_spectrum()
  print("=== 1. СПЕКТР ЯДРА K-SCSL (D=3) ===")
  print("Собственные значения и кратности L_27:", spec)
  print("Зеркальный спектр L_norm:", norm_spec, "\n")

  norm_eq, vec_eq = model.simulate_pleroma_projection(perturbation=0.0)
  norm_br, vec_br = model.simulate_pleroma_projection(perturbation=1.0)
  print("=== 2. ПРОЕКЦИЯ 4D-ПОДСИСТЕМЫ {2,2,2,2} ===")
  print(f"Равновесие: норма 4D = {norm_eq:.2e}, отклик 3D = {vec_eq}")
  print(f"Флуктуация: норма 4D = {norm_br:.4f}, диполь 3D = {vec_br}\n")

  print("=== 3. БАШНЯ СИМПЛЕКСОВ (D=3 -> D=26) ===")
  for row in model.build_simplex_tower():
    print(
        f"D={row['D']:2d} | Вершин: {row['vertices']:2d} | Ребер:"
        f" {row['edges']:3d} | Видимость 3D: {str(row['visibility']):6s}"
    )

  e0, ef, err = model.integrate_phi6_dynamics()
  print("\n=== 4. ВЕРИФИКАЦИЯ ЛАГРАНЖИАНА PHI^6 (1000 ШАГОВ) ===")
  print(
      f"E_0 = {e0:.6f} | E_final = {ef:.6f} | Относит. дрейф энергии:"
      f" {err:.2e}"
  )
