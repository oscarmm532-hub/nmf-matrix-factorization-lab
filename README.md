# Non-negative Matrix Factorization (NMF) vs. Truncated SVD

A from-scratch **Non-negative Matrix Factorization (NMF)** workstation built with **Python**, **NumPy**, **Pandas**, **Matplotlib**, and **Streamlit**, implementing **Lee & Seung multiplicative updates** for **Frobenius** and **KL-Divergence** objectives alongside **Truncated SVD** to demonstrate **parts-based sparse representations** ($V \approx WH,\; W, H \ge 0$).

🚀 **Live Demo:** [Try the NMF vs. SVD Matrix Factorization Lab Here](https://oscar-nmf-factorization.streamlit.app/)

## Modular NMF Architecture
```mermaid
flowchart LR
    A["Non-Negative Matrix V<br/>Geometric Parts • Thermal • Topic-Term"] --> B["NMF (Lee & Seung)<br/>Multiplicative Updates (W, H ≥ 0)"]
    A --> C["Baseline Factorizer<br/>Truncated SVD (Signed)"]
    B --> D["Objective Tracking<br/>Frobenius • KL-Divergence"]
    B --> E["Sparsity & Basis Maps<br/>Localized Parts (W)"]
    C --> F["Side-by-Side Analysis<br/>Rel. Error • Negative %"]
    E --> F
```

## Project Structure
* `src/nmf.py` — Implements **Lee & Seung multiplicative updates (`fit_nmf`)** for both **Frobenius** and **KL-Divergence** objectives with column normalization, sparsity computation (`compute_sparsity`), and **Truncated SVD (`fit_truncated_svd`)** as an unconstrained baseline.
* `src/datasets.py` — Generates three interpretable non-negative synthetic datasets (`Geometric Parts (8×8)`, `Thermal Spectrum Blocks`, and `Synthetic Topic-Term Matrix`) with configurable additive noise.
* `app.py` — Interactive Streamlit workstation with controls for dataset, latent rank ($k$), objective function, iterations, sample count, and noise, plotting original vs. reconstructed matrices (**NMF vs. SVD**), learned basis factors ($W$), monotonic convergence curves, and a factorization diagnostics table.
* `requirements.txt` — Lightweight project dependencies (`numpy`, `pandas`, `matplotlib`, `streamlit`).

## Key Technical Highlights
* **Pure NumPy Multiplicative Updates:** Guarantees monotonic descent for both Euclidean (Frobenius) and generalized KL-Divergence losses without `scikit-learn` or `scipy`.
* **Parts-Based Interpretability:** Contrasts strictly non-negative, sparse **NMF** bases against sign-canceling **SVD** components across image patches, spectral blocks, and topic-term counts.
* **Quantitative Diagnostics:** Tracks relative Frobenius reconstruction error, basis sparsity percentage in $W$, negative-entry percentage in SVD, and execution time in milliseconds.
<img width="927" height="367" alt="image" src="https://github.com/user-attachments/assets/aef22727-0b8f-43c3-ac69-967b8dbf31e0" />

