import time
import numpy as np


def _frobenius_error(V: np.ndarray, V_hat: np.ndarray) -> float:
  """Norma de Frobenius ||V - V_hat||_F."""
  return float(np.linalg.norm(V - V_hat, ord="fro"))


def _kl_divergence(V: np.ndarray, V_hat: np.ndarray, eps: float = 1e-10) -> float:
  """Divergencia KL generalizada D(V || V_hat)."""
  V_safe = np.maximum(V, eps)
  VH_safe = np.maximum(V_hat, eps)
  return float(np.sum(V_safe * np.log(V_safe / VH_safe) - V_safe + VH_safe))


def compute_sparsity(M: np.ndarray, tol: float = 1e-3) -> float:
  """Porcentaje de elementos cercanos a cero (|m_ij| <= tol * max(|M|))."""
  scale = max(float(np.max(np.abs(M))), 1e-12)
  return float(np.mean(np.abs(M) <= tol * scale) * 100.0)


def fit_nmf(
    V: np.ndarray,
    n_components: int = 4,
    objective: str = "Frobenius",
    max_iter: int = 200,
    seed: int = 42,
    eps: float = 1e-9,
) -> dict:
  """NMF mediante actualizaciones multiplicativas de Lee & Seung (V ≈ W @ H)."""
  t0 = time.perf_counter()
  rng = np.random.default_rng(seed)
  m, n = V.shape
  k = int(n_components)

  V_pos = np.maximum(V.astype(float), 0.0)
  avg = max(float(np.sqrt(np.mean(V_pos) / max(k, 1))), 1e-3)
  W = np.abs(rng.normal(avg, avg * 0.5, size=(m, k))) + eps
  H = np.abs(rng.normal(avg, avg * 0.5, size=(k, n))) + eps

  loss_history: list[float] = []
  frob_history: list[float] = []
  ones_mn = np.ones((m, n), dtype=float)

  for _ in range(max_iter):
    WH = np.maximum(W @ H, eps)
    if objective == "KL-Divergence":
      ratio = V_pos / WH
      # Actualización de H
      H *= (W.T @ ratio) / np.maximum(W.T @ ones_mn, eps)
      H = np.maximum(H, eps)
      WH = np.maximum(W @ H, eps)
      ratio = V_pos / WH
      # Actualización de W
      W *= (ratio @ H.T) / np.maximum(ones_mn @ H.T, eps)
      W = np.maximum(W, eps)
      WH = np.maximum(W @ H, eps)
      loss_val = _kl_divergence(V_pos, WH)
    else:
      # Frobenius (Euclidiana)
      H *= (W.T @ V_pos) / np.maximum((W.T @ W) @ H, eps)
      H = np.maximum(H, eps)
      W *= (V_pos @ H.T) / np.maximum(W @ (H @ H.T), eps)
      W = np.maximum(W, eps)
      WH = W @ H
      loss_val = _frobenius_error(V_pos, WH)

    loss_history.append(loss_val)
    frob_history.append(_frobenius_error(V_pos, WH))

  # Normalizar columnas de W para facilitar la visualización de bases
  col_norms = np.maximum(np.linalg.norm(W, axis=0, keepdims=True), eps)
  W_norm = W / col_norms
  H_scaled = H * col_norms.T
  V_hat = W_norm @ H_scaled

  elapsed_ms = (time.perf_counter() - t0) * 1000.0
  rel_error = _frobenius_error(V_pos, V_hat) / max(float(np.linalg.norm(V_pos, "fro")), eps)

  return {
      "W": W_norm,
      "H": H_scaled,
      "V_hat": V_hat,
      "loss_history": np.array(loss_history, dtype=float),
      "frob_history": np.array(frob_history, dtype=float),
      "final_frob": _frobenius_error(V_pos, V_hat),
      "final_kl": _kl_divergence(V_pos, V_hat),
      "rel_error_pct": float(rel_error * 100.0),
      "sparsity_W": compute_sparsity(W_norm),
      "sparsity_H": compute_sparsity(H_scaled),
      "runtime_ms": float(elapsed_ms),
  }


def fit_truncated_svd(V: np.ndarray, n_components: int = 4) -> dict:
  """Línea base SVD truncado (sin restricción de no negatividad)."""
  t0 = time.perf_counter()
  k = int(n_components)
  U, S, Vt = np.linalg.svd(V.astype(float), full_matrices=False)
  U_k = U[:, :k]
  S_k = S[:k]
  Vt_k = Vt[:k, :]

  W_svd = U_k * np.sqrt(np.maximum(S_k, 0.0))[None, :]
  H_svd = np.sqrt(np.maximum(S_k, 0.0))[:, None] * Vt_k
  V_hat = W_svd @ H_svd

  elapsed_ms = (time.perf_counter() - t0) * 1000.0
  frob = _frobenius_error(V, V_hat)
  rel_error = frob / max(float(np.linalg.norm(V, "fro")), 1e-9)
  neg_pct = float(np.mean(W_svd < -1e-4) * 100.0)

  return {
      "W": W_svd,
      "H": H_svd,
      "V_hat": V_hat,
      "final_frob": frob,
      "rel_error_pct": float(rel_error * 100.0),
      "sparsity_W": compute_sparsity(W_svd),
      "neg_pct_W": neg_pct,
      "runtime_ms": float(elapsed_ms),
  }
