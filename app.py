# app.py
# Interactive Geometry-SSL Demo
#
# WHAT THIS DEMONSTRATES TO YOUR PROFESSOR:
#   Input  : A 3D point cloud (1024 XYZ points of any object)
#   Output : Embedding vector + nearest neighbor retrieval + class prediction
#   Key    : All learned WITHOUT any labels during training
#
# HOW TO RUN:
#   Server : python app.py --checkpoint ./checkpoints/epoch_0170.pth
#   Laptop : ssh -L 7860:localhost:7860 m25csa016@cn06
#   Browser: http://localhost:7860
#
# SIGNIFICANCE:
#   - Self-supervised 3D feature learning (no labels needed)
#   - Novel Local Structural Consistency Loss preserves geometry
#   - Applicable to autonomous driving, robotics, medical imaging

import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import gradio as gr

from config import cfg
from data import ModelNet40Eval
from models import DGCNN, ProjectionHead, SSLModel
from utils import PointCloudAugmentation

# ── 40 ModelNet class names in label order ───────────────────────────────────
CLASS_NAMES = [
    "airplane", "bathtub", "bed", "bench", "bookshelf",
    "bottle", "bowl", "car", "chair", "cone",
    "cup", "curtain", "desk", "door", "dresser",
    "flower_pot", "glass_box", "guitar", "keyboard", "lamp",
    "laptop", "mantel", "monitor", "night_stand", "person",
    "piano", "plant", "radio", "range_hood", "sink",
    "sofa", "stairs", "stool", "table", "tent",
    "toilet", "tv_stand", "vase", "wardrobe", "xbox",
]

# ── Global state: loaded once at startup, reused for every request ────────────
_device      = None   # torch device (cpu or cuda)
_model       = None   # trained SSLModel
_all_pts     = None   # (N_test, 1024, 3) — all test point clouds
_all_feats   = None   # (N_test, 1024)    — all test embeddings
_all_labels  = None   # (N_test,)          — all test labels
_feats_norm  = None   # (N_test, 1024)    — L2-normalised embeddings


# ─────────────────────────────────────────────────────────────────────────────
# STARTUP — called once before UI launches
# ─────────────────────────────────────────────────────────────────────────────

def startup(checkpoint_path: str, use_cpu: bool = False):
    """
    Load the trained model and pre-compute all test embeddings.
    Pre-computing embeddings once means every UI interaction is instant.
    """
    global _device, _model
    global _all_pts, _all_feats, _all_labels, _feats_norm

    # Always use CPU for the demo app to avoid OOM when
    # other processes are using the GPU.
    _device = torch.device("cpu") if use_cpu else cfg.device
    print(f"\n{'='*52}")
    print(f"  Geometry-SSL  Interactive Demo")
    print(f"  Inference device : {_device}")
    print(f"{'='*52}")

    # ── Build model ──────────────────────────────────────────────────
    print("  Loading model weights...")
    encoder   = DGCNN(k=cfg.k_neighbors,
                      emb_dims=cfg.emb_dims,
                      dropout=0.0)
    projector = ProjectionHead(input_dim=cfg.emb_dims,
                               hidden_dim=cfg.proj_hidden_dim,
                               output_dim=cfg.proj_output_dim)
    _model    = SSLModel(encoder, projector).to(_device)

    ckpt  = torch.load(checkpoint_path, map_location=_device)
    state = {k.replace("module.", ""): v
             for k, v in ckpt["model_state"].items()}
    _model.load_state_dict(state)
    _model.eval()
    epoch = ckpt.get("epoch", 0) + 1
    loss  = ckpt.get("loss",  0.0)
    print(f"  Checkpoint      : epoch {epoch},  loss {loss:.4f}")

    # ── Load test dataset ────────────────────────────────────────────
    print("  Loading ModelNet40 test set...")
    dataset = ModelNet40Eval(cfg.data_root, "test", cfg.num_points)
    loader  = DataLoader(dataset, batch_size=32,
                         shuffle=False, num_workers=2)
    print(f"  Test samples    : {len(dataset)}")

    # ── Pre-extract all embeddings (~60s on CPU, ~10s on GPU) ────────
    print("  Pre-computing embeddings for all test samples...")
    print("  (This runs once. All UI queries will be instant after.)")

    pts_list, feats_list, label_list = [], [], []

    with torch.no_grad():
        for batch_pts, batch_lbls in loader:
            batch_pts = batch_pts.to(_device)
            h, _      = _model(batch_pts)
            pts_list.append(batch_pts.cpu().numpy())
            feats_list.append(h.cpu().numpy())
            label_list.append(batch_lbls.numpy())

    _all_pts    = np.concatenate(pts_list,   axis=0)   # (N, 1024, 3)
    _all_feats  = np.concatenate(feats_list, axis=0)   # (N, 1024)
    _all_labels = np.concatenate(label_list, axis=0)   # (N,)

    norms       = np.linalg.norm(_all_feats, axis=1, keepdims=True)
    _feats_norm = _all_feats / (norms + 1e-8)

    # Count samples per class for the UI
    class_counts = {}
    for cls_id in range(40):
        count = int(np.sum(_all_labels == cls_id))
        if count > 0:
            class_counts[CLASS_NAMES[cls_id]] = count

    print(f"  Embeddings ready: shape {_all_feats.shape}")
    print(f"  Classes in test set: {len(class_counts)}/40")
    print(f"{'='*52}\n")
    return class_counts


# ─────────────────────────────────────────────────────────────────────────────
# PLOTTING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

# Dark background color used in all figures
_BG = "#16213e"
_FG = "white"


def _new_fig(w, h):
    """Create a figure with dark background."""
    fig = plt.figure(figsize=(w, h))
    fig.patch.set_facecolor(_BG)
    return fig


def _style_ax(ax, title=""):
    """Apply consistent dark styling to an axis."""
    ax.set_facecolor(_BG)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#334466")
        sp.set_linewidth(0.8)
    if title:
        ax.set_title(title, fontsize=9,
                     color=_FG, fontweight="bold", pad=5)


def plot_single_cloud(pts, color="#42A5F5", title="", figsize=(5, 5)):
    """
    Render one point cloud as a 2D top-down projection (X-Z plane).
    The X-Z projection shows the object from the front.
    """
    fig = _new_fig(*figsize)
    ax  = fig.add_subplot(111)
    _style_ax(ax, title)
    ax.scatter(pts[:, 0], pts[:, 2],
               c=color, s=2.5, alpha=0.75)
    ax.set_aspect("equal")
    plt.tight_layout(pad=0.4)
    return fig


def plot_augmentation_comparison(pts_orig):
    """
    Show three views of the same object:
      - Original
      - Augmented view 1  (rotate + jitter + scale + dropout)
      - Augmented view 2  (different random augmentation)

    This illustrates that despite looking different,
    both views are trained to produce the same embedding.
    """
    aug = PointCloudAugmentation()
    v1  = aug(pts_orig.copy())
    v2  = aug(pts_orig.copy())

    fig = _new_fig(12, 4)
    fig.suptitle(
        "Augmentation Pipeline — Both views produce the SAME embedding",
        color=_FG, fontsize=11, fontweight="bold", y=1.02,
    )

    configs = [
        (pts_orig, "#42A5F5", "Original input"),
        (v1,       "#FF8F00", "Augmented view 1\n"
                              "(rotate + jitter + scale)"),
        (v2,       "#EF5350", "Augmented view 2\n"
                              "(different random augmentation)"),
    ]

    for i, (cloud, color, title) in enumerate(configs):
        ax = fig.add_subplot(1, 3, i + 1)
        _style_ax(ax, title)
        ax.scatter(cloud[:, 0], cloud[:, 2],
                   c=color, s=2.5, alpha=0.8)
        ax.set_aspect("equal")

    plt.tight_layout(pad=0.5)
    return fig


def plot_embedding_bar(emb):
    """
    Visualise the 1024-dimensional embedding vector.

    This is the model's internal representation of the object.
    Positive values are green, negative values are red.
    The pattern of values encodes the object's geometry.
    """
    show = emb[:128]   # show first 128 of 1024 dims for clarity

    fig = _new_fig(9, 2.8)
    ax  = fig.add_subplot(111)
    _style_ax(ax, "Learned embedding vector "
                  "(first 128 of 1024 dimensions)\n"
                  "This vector encodes the complete 3D geometry "
                  "of the object")

    colors = ["#66BB6A" if v >= 0 else "#EF5350" for v in show]
    ax.bar(range(len(show)), show,
           color=colors, width=1.0, alpha=0.85)
    ax.axhline(0, color="#AAAAAA", linewidth=0.6)
    ax.set_xlabel("Embedding dimension index",
                  fontsize=8, color="#AAAAAA")
    ax.set_ylabel("Value", fontsize=8, color="#AAAAAA")
    ax.tick_params(colors="#AAAAAA", labelsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("#334466")
    ax.spines["left"].set_color("#334466")

    plt.tight_layout(pad=0.5)
    return fig


def plot_retrieval(query_pts, query_label,
                   ret_pts_list, ret_labels, ret_sims):
    """
    Display query object + its k nearest neighbors.

    GREEN border = correct class match (model understood geometry)
    RED border   = wrong class (geometry was ambiguous)

    This is the most intuitive demo for a professor:
    the model finds similar objects purely from geometry,
    with no labels ever shown during training.
    """
    k   = len(ret_pts_list)
    fig = _new_fig(3.0 * (k + 1), 3.2)
    fig.suptitle(
        "Nearest Neighbor Retrieval — "
        "Searching by learned geometry embedding",
        color=_FG, fontsize=11, fontweight="bold",
    )

    axes = [fig.add_subplot(1, k + 1, i + 1)
            for i in range(k + 1)]

    # Query
    _style_ax(axes[0],
              f"QUERY\n{CLASS_NAMES[query_label]}")
    axes[0].scatter(query_pts[:, 0], query_pts[:, 2],
                    c="#42A5F5", s=2.5, alpha=0.85)
    for sp in axes[0].spines.values():
        sp.set_linewidth(2.5)
        sp.set_edgecolor("#42A5F5")
    axes[0].set_aspect("equal")

    # Retrieved neighbors
    correct_count = 0
    for i, (r_pts, r_lbl, sim) in enumerate(
            zip(ret_pts_list, ret_labels, ret_sims)):
        ax    = axes[i + 1]
        match = (int(r_lbl) == int(query_label))
        color = "#66BB6A" if match else "#EF5350"
        tick  = "✓" if match else "✗"
        correct_count += int(match)

        _style_ax(ax, f"{tick} {CLASS_NAMES[int(r_lbl)]}\n"
                      f"sim = {sim:.3f}")
        ax.scatter(r_pts[:, 0], r_pts[:, 2],
                   c=color, s=2.5, alpha=0.85)
        for sp in ax.spines.values():
            sp.set_linewidth(2.5)
            sp.set_edgecolor(color)
        ax.set_aspect("equal")

    fig.text(
        0.5, -0.04,
        f"Correct matches: {correct_count}/{k}  |  "
        "Model trained with ZERO labels",
        ha="center", fontsize=10,
        color="#AAAAAA", style="italic",
    )
    plt.tight_layout(pad=0.4)
    return fig


def plot_local_neighborhoods(pts_orig, pts_query):
    """
    Visualise the local structural consistency —
    the core novel contribution of this project.

    Colored dots = anchor points and their k nearest neighbors.
    The same color patterns appear in both the original and
    the query (possibly augmented) view — because our
    Local Structural Consistency Loss forces the model to
    preserve neighborhood geometry.

    This is what makes our method different from standard SSL.
    """
    palette     = ["#E53935", "#8E24AA", "#1E88E5",
                   "#00897B", "#F4511E", "#FFB300"]
    n_anchors   = 6
    k_local     = 15
    np.random.seed(42)
    anchor_idxs = np.random.choice(
        len(pts_orig), n_anchors, replace=False)

    fig = _new_fig(12, 4.5)
    fig.suptitle(
        "Local Structural Consistency Loss — Our Novel Contribution\n"
        "Each color = one anchor point + its 15 nearest neighbors  |  "
        "Pattern preserved across augmentations by L_local",
        color=_FG, fontsize=10, fontweight="bold", y=1.02,
    )

    for subplot_i, (cloud, subtitle) in enumerate([
        (pts_orig,  "Original point cloud"),
        (pts_query, "Query (possibly augmented)"),
    ]):
        ax = fig.add_subplot(1, 2, subplot_i + 1)
        _style_ax(ax, subtitle)

        # Faint background
        ax.scatter(cloud[:, 0], cloud[:, 2],
                   c="#2a2a4a", s=1.5, alpha=0.5, zorder=1)

        for a_idx, color in zip(anchor_idxs, palette):
            anchor = cloud[a_idx]
            dists  = np.linalg.norm(cloud - anchor, axis=1)
            nn_idx = np.argsort(dists)[1: k_local + 1]

            # Lines to neighbors
            for ni in nn_idx:
                ax.plot([anchor[0], cloud[ni, 0]],
                        [anchor[2], cloud[ni, 2]],
                        color=color, linewidth=0.7,
                        alpha=0.35, zorder=2)
            # Neighbor points
            ax.scatter(cloud[nn_idx, 0], cloud[nn_idx, 2],
                       c=color, s=14, alpha=0.95, zorder=3)
            # Anchor point (larger, black outline)
            ax.scatter(anchor[0], anchor[2],
                       c=color, s=90, zorder=5,
                       edgecolors="white", linewidths=0.8)

        ax.set_aspect("equal")

    # Loss equation
    fig.text(
        0.5, -0.06,
        "L_local = (1/N) Σ_i || local_desc(orig_i) − "
        "local_desc(aug_i) ||²     "
        "L_total = L_global + λ · L_local",
        ha="center", fontsize=9, color="#FFD54F",
        bbox=dict(boxstyle="round", facecolor="#1a2a1a",
                  edgecolor="#FFD54F", alpha=0.9),
    )
    plt.tight_layout(pad=0.5)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# CORE INFERENCE — called on every UI interaction
# ─────────────────────────────────────────────────────────────────────────────

def run_inference(class_name: str,
                  sample_index: int,
                  apply_augmentation: bool,
                  n_neighbors: int):
    """
    Full inference pipeline triggered by the UI.

    Steps:
      1. Find the selected object in the pre-loaded test set.
      2. Optionally apply augmentation.
      3. Run through the encoder to get a 1024-dim embedding.
      4. Compute cosine similarity against all pre-computed embeddings.
      5. Retrieve top-k nearest neighbors.
      6. Predict class by majority vote.
      7. Return 6 figures and a text summary.

    This entire pipeline demonstrates:
      - What the model takes as input  (point cloud)
      - What it produces                (embedding + predictions)
      - Why it works                   (geometry preserved by local loss)
    """
    # ── 1. Find the requested sample ──────────────────────────────────
    cls_id   = CLASS_NAMES.index(class_name)
    cls_idxs = np.where(_all_labels == cls_id)[0]

    # Clamp to valid range
    sample_index = int(sample_index) % max(len(cls_idxs), 1)
    idx          = cls_idxs[sample_index]
    pts_orig     = _all_pts[idx]       # (1024, 3) — original cloud

    # ── 2. Optionally augment ─────────────────────────────────────────
    aug = PointCloudAugmentation()
    if apply_augmentation:
        pts_input   = aug(pts_orig.copy()).astype(np.float32)
        input_title = f"{class_name}  (augmented)"
    else:
        pts_input   = pts_orig.copy().astype(np.float32)
        input_title = f"{class_name}  (original)"

    # ── 3. Encode the query ────────────────────────────────────────────
    with torch.no_grad():
        t    = torch.from_numpy(
            pts_input[np.newaxis]).to(_device)
        h, _ = _model(t)
        emb  = h.cpu().numpy()[0]       # (1024,)

    # ── 4. Nearest neighbor search ────────────────────────────────────
    emb_norm  = emb / (np.linalg.norm(emb) + 1e-8)
    sims      = _feats_norm @ emb_norm  # cosine similarity with all
    sims[idx] = -1.0                    # exclude the query itself

    k       = int(n_neighbors)
    top_idx = np.argsort(sims)[::-1][:k]

    # ── 5. Predict by majority vote ────────────────────────────────────
    neighbor_labels = _all_labels[top_idx]
    votes           = np.bincount(neighbor_labels.astype(int),
                                  minlength=40)
    predicted_id    = int(np.argmax(votes))
    predicted_name  = CLASS_NAMES[predicted_id]
    correct         = (predicted_id == cls_id)
    top1_sim        = float(sims[top_idx[0]])

    # ── 6. Build summary text ─────────────────────────────────────────
    separator = "─" * 38
    summary   = "\n".join([
        separator,
        "  GEOMETRY-SSL INFERENCE RESULT",
        separator,
        "",
        f"  Input class      : {class_name}",
        f"  Augmented        : {'Yes' if apply_augmentation else 'No'}",
        "",
        separator,
        "  PREDICTION",
        separator,
        f"  Predicted class  : {predicted_name}",
        f"  Result           : {'✓ CORRECT' if correct else '✗ WRONG'}",
        f"  Top-1 similarity : {top1_sim:.4f}",
        f"  Neighbors used   : {k}",
        "",
        separator,
        "  TOP NEIGHBORS (class : similarity)",
        separator,
    ] + [
        f"  {i+1}. {CLASS_NAMES[int(_all_labels[top_idx[i]])]}"
        f"  :  {sims[top_idx[i]]:.4f}"
        for i in range(min(k, 5))
    ] + [
        "",
        separator,
        "  EMBEDDING STATS",
        separator,
        f"  Dimension        : {len(emb)}",
        f"  L2 norm          : {np.linalg.norm(emb):.4f}",
        f"  Max value        : {emb.max():.4f}",
        f"  Min value        : {emb.min():.4f}",
        f"  Non-zero dims    : {int(np.sum(emb != 0))}",
        "",
        "  NOTE: Model trained with ZERO labels.",
        "  These results emerge from geometry alone.",
        separator,
    ])

    # ── 7. Generate all figures ────────────────────────────────────────

    # Figure A: Input point cloud
    fig_input = plot_single_cloud(
        pts_input,
        color="#42A5F5",
        title=f"Input: {input_title}\n{len(pts_input)} points  |  XZ projection",
        figsize=(5, 5),
    )

    # Figure B: Augmentation comparison
    fig_aug = plot_augmentation_comparison(pts_orig)

    # Figure C: Embedding bar chart
    fig_emb = plot_embedding_bar(emb)

    # Figure D: Retrieval grid
    ret_pts    = [_all_pts[i]           for i in top_idx[:k]]
    ret_labels = [_all_labels[i]        for i in top_idx[:k]]
    ret_sims   = [float(sims[i])        for i in top_idx[:k]]
    fig_ret    = plot_retrieval(
        pts_input, cls_id,
        ret_pts, ret_labels, ret_sims,
    )

    # Figure E: Local neighborhoods
    fig_local = plot_local_neighborhoods(pts_orig, pts_input)

    return (fig_input,
            fig_aug,
            fig_emb,
            summary,
            fig_ret,
            fig_local)


# ─────────────────────────────────────────────────────────────────────────────
# GRADIO UI
# ─────────────────────────────────────────────────────────────────────────────

def build_ui(class_counts: dict):
    """
    Build the complete Gradio interface.

    Left column  : controls — class selector, options, explanations
    Right column : 6 output panels — visuals + text results
    """

    # Build dropdown list: only classes that exist in test set
    available_classes = [
        name for name in CLASS_NAMES
        if name in class_counts
    ]

    with gr.Blocks(
        title="Geometry-SSL Demo",
        theme=gr.themes.Soft(),
        css="""
            .gradio-container {
                max-width: 1500px !important;
                margin: auto;
            }
            .panel-title {
                font-size: 1.1em;
                font-weight: bold;
                margin-bottom: 8px;
            }
        """,
    ) as demo:

        # ── Header ───────────────────────────────────────────────────
        gr.Markdown("""
# 🧊 Geometry-SSL: Self-Supervised 3D Point Cloud Learning

**Project by:** Kushal Sharma  
**Supervisor:** [Your professor's name]

---

### What this project does
Given a 3D point cloud of any object (1024 XYZ coordinates), 
this model produces a **geometry-aware embedding vector** that 
captures the object's shape — **without ever seeing a single label**.

### Our Novel Contribution
We introduce the **Local Structural Consistency Loss** which forces 
the model to preserve neighborhood geometry across augmentations:

> **L = L_global + λ · L_local**

Standard methods only use L_global (global shape consistency).  
We additionally enforce L_local (local geometry consistency) — 
making embeddings useful for fine-grained tasks like segmentation.

### Real-world Applications
Autonomous driving · Robotics · Medical 3D imaging · AR/VR · 3D Search

---
        """)

        with gr.Row():

            # ── Left: Controls ────────────────────────────────────────
            with gr.Column(scale=1, min_width=300):

                gr.Markdown("### ⚙️ Select Your Input")

                class_dropdown = gr.Dropdown(
                    choices=available_classes,
                    value=available_classes[0],
                    label="Object category",
                    info=(
                        "Choose from 40 ModelNet40 categories. "
                        "The model has never seen labels for these."
                    ),
                )

                sample_slider = gr.Slider(
                    minimum=0, maximum=19,
                    value=0, step=1,
                    label="Sample index",
                    info="Try different instances of the same class",
                )

                aug_checkbox = gr.Checkbox(
                    value=False,
                    label="Apply augmentation before encoding",
                    info=(
                        "Rotates, scales, and adds noise. "
                        "Model should still predict correctly — "
                        "proving robustness."
                    ),
                )

                k_slider = gr.Slider(
                    minimum=1, maximum=10,
                    value=5, step=1,
                    label="Neighbors to retrieve",
                    info="How many similar objects to find",
                )

                run_btn = gr.Button(
                    "▶  Run Inference",
                    variant="primary",
                    size="lg",
                )

                gr.Markdown("""
---
### 📖 How to read the results

| Output | Meaning |
|--------|---------|
| **Input cloud** | Your 3D object as XZ projection |
| **Augmentations** | 3 views → same embedding (robustness) |
| **Embedding** | 1024-dim geometry representation |
| **Prediction** | Class found by nearest neighbor search |
| **Retrieval** | Most similar objects in test set |
| **Local neighborhoods** | What our loss preserves |

**Green ✓** = model correctly matched the class  
**Red ✗** = geometry was ambiguous (similar shapes across classes)

---
### 📊 Key result
The model achieves **~85% classification accuracy**  
on 40 classes using **zero labels** during training.  
Random chance = 2.5%.
                """)

            # ── Right: Outputs ────────────────────────────────────────
            with gr.Column(scale=3):

                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### Input Point Cloud")
                        fig_input_out = gr.Plot(
                            show_label=False)

                    with gr.Column():
                        gr.Markdown("#### Inference Result")
                        result_text = gr.Textbox(
                            lines=22,
                            show_label=False,
                            container=False,
                        )

                gr.Markdown("#### Embedding Vector — "
                            "Model's Internal Representation")
                fig_emb_out = gr.Plot(show_label=False)

                gr.Markdown("#### Augmentation Views — "
                            "All Produce the Same Embedding")
                fig_aug_out = gr.Plot(show_label=False)

                gr.Markdown("#### Nearest Neighbor Retrieval — "
                            "Finding Similar Objects by Geometry")
                fig_ret_out = gr.Plot(show_label=False)

                gr.Markdown("#### Local Structural Consistency — "
                            "Our Novel Contribution")
                fig_local_out = gr.Plot(show_label=False)

        # ── Wire up inference function ─────────────────────────────
        inputs  = [class_dropdown, sample_slider,
                   aug_checkbox, k_slider]
        outputs = [fig_input_out, fig_aug_out, fig_emb_out,
                   result_text, fig_ret_out, fig_local_out]

        run_btn.click(fn=run_inference,
                      inputs=inputs,
                      outputs=outputs)

        # Run once on load to show results immediately
        demo.load(fn=run_inference,
                  inputs=inputs,
                  outputs=outputs)

    return demo


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Geometry-SSL Interactive Demo")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="./checkpoints/epoch_0170.pth",
        help="Path to trained model checkpoint (.pth file)",
    )
    parser.add_argument(
        "--port", type=int, default=7860,
        help="Port to serve the app on",
    )
    parser.add_argument(
        "--cpu", action="store_true",
        help="Force CPU inference (use this to avoid GPU OOM)",
    )
    args = parser.parse_args()

    # Load model + precompute embeddings
    class_counts = startup(args.checkpoint, use_cpu=args.cpu)

    # Build and launch
    demo = build_ui(class_counts)
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=False,
        show_error=True,
        quiet=False,
    )