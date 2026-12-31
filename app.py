import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from datasets import generate_nmf_dataset
from nmf import fit_nmf, fit_truncated_svd

st.set_page_config(
    page_title="NMF vs. SVD Matrix Factorization Lab",
    page_icon="🧩",
    layout="wide",
)

st.title("🧩 Non-negative Matrix Factorization (NMF) vs. Truncated SVD")
st.markdown(
    "From-scratch **NMF** using **Lee & Seung multiplicative updates** (**Frobenius** vs."
    " **KL-Divergence**) built with **Python**, **NumPy**, **Pandas**, **Matplotlib**, and"
    " **Streamlit**, illustrating **parts-based sparse representations** ($V \\approx WH,\\;"
    " W, H \\ge 0$) compared against unconstrained **Truncated SVD**."
)

with st.sidebar:
  st.header("NMF & Dataset Controls")
  dataset_name = st.selectbox(
      "Non-Negative Matrix Dataset",
      ["Geometric Parts (8×8)", "Thermal Spectrum Blocks", "Synthetic Topic-Term Matrix"],
      index=0,
  )
  rank_k = st.slider("Latent Rank (k)", 2, 8, 4, 1)
  objective = st.selectbox("NMF Objective Function", ["Frobenius", "KL-Divergence"], index=0)
  max_iter = st.slider("Multiplicative Update Iterations", 40, 400, 180, 20)
  n_samples = st.slider("Number of Samples (Columns)", 30, 100, 60, 5)
  noise = st.slider("Additive Noise Level", 0.00, 0.30, 0.08, 0.02)
  seed = st.number_input("Random Seed", min_value=1, max_value=999, value=42, step=1)

data = generate_nmf_dataset(
    name=dataset_name,
    n_samples=n_samples,
    noise=noise,
    seed=int(seed),
)
V = data["V"]

nmf = fit_nmf(
    V,
    n_components=rank_k,
    objective=objective,
    max_iter=max_iter,
    seed=int(seed),
)
svd = fit_truncated_svd(V, n_components=rank_k)

m1, m2, m3, m4 = st.columns(4)
m1.metric("NMF Rel. Error", f"{nmf['rel_error_pct']:.2f}%")
m2.metric("SVD Rel. Error", f"{svd['rel_error_pct']:.2f}%", delta=f"{nmf['rel_error_pct'] - svd['rel_error_pct']:+.2f}% gap")
m3.metric("NMF Basis Sparsity (W)", f"{nmf['sparsity_W']:.1f}%")
m4.metric("SVD Negative Entries (W)", f"{svd['neg_pct_W']:.1f}%")

st.subheader("1. Matrix Reconstruction: Original V vs. NMF vs. Truncated SVD")
fig1, axes = plt.subplots(1, 3, figsize=(12.2, 3.6), dpi=120)
vmax = float(np.percentile(V, 99.5))

im0 = axes[0].imshow(V, aspect="auto", cmap="viridis", vmin=0.0, vmax=vmax)
axes[0].set_title("Original Non-Negative Matrix V", fontsize=9.6, fontweight="bold")
axes[0].set_ylabel(data["row_label"], fontsize=8.0)
axes[0].set_xlabel(data["col_label"], fontsize=8.0)

axes[1].imshow(nmf["V_hat"], aspect="auto", cmap="viridis", vmin=0.0, vmax=vmax)
axes[1].set_title(f"NMF ({objective}, k={rank_k}) — Err {nmf['rel_error_pct']:.1f}%", fontsize=9.6, fontweight="bold")
axes[1].set_xlabel(data["col_label"], fontsize=8.0)

axes[2].imshow(svd["V_hat"], aspect="auto", cmap="viridis", vmin=0.0, vmax=vmax)
axes[2].set_title(f"Truncated SVD (k={rank_k}) — Err {svd['rel_error_pct']:.1f}%", fontsize=9.6, fontweight="bold")
axes[2].set_xlabel(data["col_label"], fontsize=8.0)

fig1.colorbar(im0, ax=axes.ravel().tolist(), fraction=0.018, pad=0.02)
fig1.subplots_adjust(left=0.06, right=0.92, top=0.87, bottom=0.16, wspace=0.18)
st.pyplot(fig1)
plt.close(fig1)

st.subheader("2. Learned Basis Factors (W): Non-Negative Parts vs. Signed SVD")
if data["is_image"] and data["img_shape"] is not None:
  h, w = data["img_shape"]
  fig2, axes_b = plt.subplots(2, rank_k, figsize=(1.95 * rank_k + 1.5, 4.1), dpi=120)
  if rank_k == 1:
    axes_b = np.array([[axes_b[0]], [axes_b[1]]])
  for j in range(rank_k):
    axes_b[0, j].imshow(nmf["W"][:, j].reshape(h, w), cmap="magma", vmin=0.0)
    axes_b[0, j].set_title(f"NMF W{j + 1}", fontsize=8.5, fontweight="bold")
    axes_b[0, j].set_xticks([])
    axes_b[0, j].set_yticks([])

    svd_lim = max(float(np.max(np.abs(svd["W"][:, j]))), 1e-6)
    axes_b[1, j].imshow(svd["W"][:, j].reshape(h, w), cmap="coolwarm", vmin=-svd_lim, vmax=svd_lim)
    axes_b[1, j].set_title(f"SVD W{j + 1}", fontsize=8.5, fontweight="bold")
    axes_b[1, j].set_xticks([])
    axes_b[1, j].set_yticks([])
  axes_b[0, 0].set_ylabel("NMF (≥ 0)", fontsize=8.5, fontweight="bold")
  axes_b[1, 0].set_ylabel("SVD (±)", fontsize=8.5, fontweight="bold")
  fig2.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.06, hspace=0.28, wspace=0.18)
  st.pyplot(fig2)
  plt.close(fig2)
else:
  fig2, (ax_nmf_w, ax_svd_w) = plt.subplots(1, 2, figsize=(11.6, 3.3), dpi=120)
  for j in range(rank_k):
    ax_nmf_w.plot(nmf["W"][:, j], linewidth=1.7, label=f"W{j + 1}")
    ax_svd_w.plot(svd["W"][:, j], linewidth=1.7, label=f"W{j + 1}")
  ax_nmf_w.set_title("NMF Basis Profiles (W ≥ 0, Localized Parts)", fontsize=9.6, fontweight="bold")
  ax_nmf_w.set_xlabel("Feature Index")
  ax_nmf_w.legend(fontsize=7.3, ncol=2)
  ax_nmf_w.grid(True, linestyle="--", alpha=0.35)

  ax_svd_w.axhline(0.0, color="#111827", linestyle="--", linewidth=1.0)
  ax_svd_w.set_title("SVD Basis Profiles (Signed / Cancellations)", fontsize=9.6, fontweight="bold")
  ax_svd_w.set_xlabel("Feature Index")
  ax_svd_w.legend(fontsize=7.3, ncol=2)
  ax_svd_w.grid(True, linestyle="--", alpha=0.35)
  fig2.subplots_adjust(left=0.06, right=0.98, top=0.87, bottom=0.17, wspace=0.18)
  st.pyplot(fig2)
  plt.close(fig2)

st.subheader("3. Convergence Curve & Factorization Diagnostics")
fig3, ax3 = plt.subplots(figsize=(11.4, 3.1), dpi=120)
iters = np.arange(1, len(nmf["loss_history"]) + 1)
ax3.plot(iters, nmf["loss_history"], color="#2563eb", linewidth=2.1, label=f"NMF {objective} Objective")
ax3.set_xlabel("Iteration")
ax3.set_ylabel(f"{objective} Loss")
ax3.set_title(f"Lee & Seung Monotonic Descent ({objective})", fontsize=9.8, fontweight="bold")
ax3.legend(fontsize=8.0, loc="upper right")
ax3.grid(True, linestyle="--", alpha=0.35)
fig3.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.18)
st.pyplot(fig3)
plt.close(fig3)

summary_df = pd.DataFrame([
    {
        "Method": f"NMF ({objective})",
        "Rank k": rank_k,
        "Frobenius Error": round(nmf["final_frob"], 4),
        "Rel. Error (%)": round(nmf["rel_error_pct"], 2),
        "Sparsity W (%)": round(nmf["sparsity_W"], 1),
        "Negative W (%)": 0.0,
        "Runtime (ms)": round(nmf["runtime_ms"], 2),
    },
    {
        "Method": "Truncated SVD",
        "Rank k": rank_k,
        "Frobenius Error": round(svd["final_frob"], 4),
        "Rel. Error (%)": round(svd["rel_error_pct"], 2),
        "Sparsity W (%)": round(svd["sparsity_W"], 1),
        "Negative W (%)": round(svd["neg_pct_W"], 1),
        "Runtime (ms)": round(svd["runtime_ms"], 2),
    },
])
st.dataframe(summary_df, use_container_width=True, hide_index=True)
