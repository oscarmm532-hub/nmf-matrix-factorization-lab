import numpy as np


def _build_geometric_parts(n_samples: int, noise: float, rng: np.random.Generator) -> dict:
  """Genera imágenes 8x8 formadas por combinación aditiva de 4 partes geométricas."""
  side = 8
  p1 = np.zeros((side, side))
  p1[1:7, 1:3] = 1.0  # barra vertical izquierda
  p2 = np.zeros((side, side))
  p2[1:3, 1:7] = 1.0  # barra horizontal superior
  p3 = np.zeros((side, side))
  p3[5:7, 1:7] = 1.0  # barra horizontal inferior
  p4 = np.zeros((side, side))
  p4[1:7, 5:7] = 1.0  # barra vertical derecha

  W_true = np.column_stack([p1.ravel(), p2.ravel(), p3.ravel(), p4.ravel()])
  H_true = rng.uniform(0.0, 1.0, size=(4, n_samples))
  # Inducir combinaciones dispersas por muestra
  mask = rng.random(size=(4, n_samples)) > 0.45
  H_true = H_true * mask
  col_zero = np.sum(H_true, axis=0) < 1e-6
  H_true[0, col_zero] = 1.0

  V = W_true @ H_true + np.abs(rng.normal(0.0, noise, size=(side * side, n_samples)))
  return {
      "V": np.maximum(V, 0.0),
      "is_image": True,
      "img_shape": (side, side),
      "row_label": "Pixel Index (64)",
      "col_label": f"Sample Index ({n_samples})",
      "true_rank": 4,
  }


def _build_thermal_blocks(n_samples: int, noise: float, rng: np.random.Generator) -> dict:
  """Genera espectros de 4 bandas gaussianas positivas."""
  n_bands = 48
  x = np.linspace(0.0, 1.0, n_bands)
  centers = [0.18, 0.40, 0.65, 0.84]
  W_true = np.column_stack([np.exp(-((x - c) ** 2) / (2.0 * 0.055**2)) for c in centers])
  H_true = rng.gamma(shape=1.4, scale=0.8, size=(4, n_samples))
  V = W_true @ H_true + np.abs(rng.normal(0.0, noise, size=(n_bands, n_samples)))
  return {
      "V": np.maximum(V, 0.0),
      "is_image": False,
      "img_shape": None,
      "row_label": f"Frequency Band ({n_bands})",
      "col_label": f"Time Frame ({n_samples})",
      "true_rank": 4,
  }


def _build_topic_term(n_samples: int, noise: float, rng: np.random.Generator) -> dict:
  """Genera matriz sintética término-documento con 4 tópicos latentes."""
  n_terms = 40
  W_true = np.zeros((n_terms, 4), dtype=float)
  for k in range(4):
    start = k * 10
    W_true[start : start + 10, k] = rng.uniform(0.6, 1.4, size=10)
  # Pequeño solapamiento de vocabulario
  W_true += rng.uniform(0.0, 0.08, size=(n_terms, 4))
  H_true = rng.dirichlet(np.full(4, 0.45), size=n_samples).T * 2.5
  V = W_true @ H_true + np.abs(rng.normal(0.0, noise * 0.5, size=(n_terms, n_samples)))
  return {
      "V": np.maximum(V, 0.0),
      "is_image": False,
      "img_shape": None,
      "row_label": f"Vocabulary Term ({n_terms})",
      "col_label": f"Document ({n_samples})",
      "true_rank": 4,
  }


def generate_nmf_dataset(
    name: str = "Geometric Parts (8×8)",
    n_samples: int = 60,
    noise: float = 0.08,
    seed: int = 42,
) -> dict:
  rng = np.random.default_rng(seed)
  if name == "Thermal Spectrum Blocks":
    return _build_thermal_blocks(n_samples, noise, rng)
  if name == "Synthetic Topic-Term Matrix":
    return _build_topic_term(n_samples, noise, rng)
  return _build_geometric_parts(n_samples, noise, rng)
