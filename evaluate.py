# evaluate.py
# Run: python evaluate.py --checkpoint ./checkpoints/epoch_0250.pth --mode all

import os
import argparse
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")          # headless server safe
import matplotlib.pyplot as plt

from config import cfg
from data import ModelNet40Eval
from models import DGCNN, ProjectionHead, SSLModel


@torch.no_grad()
def extract_features(model, loader, device):
    model.eval()
    feats, labels = [], []
    for pts, lbl in tqdm(loader, desc="Extracting features"):
        pts = pts.to(device)
        h, _ = model(pts)
        feats.append(h.cpu().numpy())
        labels.append(lbl.numpy())
    return np.concatenate(feats), np.concatenate(labels)


def linear_evaluation(model, train_loader, test_loader, device):
    print("\n[Linear Eval] Extracting features...")
    tr_f, tr_l = extract_features(model, train_loader, device)
    te_f, te_l = extract_features(model, test_loader,  device)

    X_tr = torch.from_numpy(tr_f).float()
    y_tr = torch.from_numpy(tr_l).long()
    X_te = torch.from_numpy(te_f).float()
    y_te = torch.from_numpy(te_l).long()

    clf       = nn.Linear(X_tr.shape[1], cfg.num_classes).to(device)
    opt       = optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    sched     = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
    criterion = nn.CrossEntropyLoss()

    tr_loader = DataLoader(TensorDataset(X_tr, y_tr),
                           batch_size=256, shuffle=True)
    te_loader = DataLoader(TensorDataset(X_te, y_te),
                           batch_size=256, shuffle=False)

    best_acc = 0.0
    print("[Linear Eval] Training classifier (100 epochs)...")

    for epoch in range(100):
        clf.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            criterion(clf(xb), yb).backward()
            opt.step()
        sched.step()

        if (epoch + 1) % 10 == 0:
            clf.eval()
            correct = total = 0
            with torch.no_grad():
                for xb, yb in te_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    correct += (clf(xb).argmax(1) == yb).sum().item()
                    total   += yb.size(0)
            acc      = correct / total * 100
            best_acc = max(best_acc, acc)
            print(f"  Epoch {epoch+1:>3}  Test Acc: {acc:.2f}%")

    print(f"\n[Linear Eval] Best Accuracy: {best_acc:.2f}%")
    return best_acc


def knn_evaluation(model, train_loader, test_loader, device, k=5):
    print("\n[KNN Eval] Extracting features...")
    tr_f, tr_l = extract_features(model, train_loader, device)
    te_f, te_l = extract_features(model, test_loader,  device)

    knn_clf = KNeighborsClassifier(n_neighbors=k, metric="cosine", n_jobs=-1)
    knn_clf.fit(tr_f, tr_l)
    acc = accuracy_score(te_l, knn_clf.predict(te_f)) * 100
    print(f"[KNN Eval] KNN-{k} Accuracy: {acc:.2f}%")
    return acc


def tsne_visualization(model, test_loader, device,
                       save_path="tsne_results.png"):
    print("\n[t-SNE] Extracting features...")
    feats, labels = extract_features(model, test_loader, device)

    n   = min(cfg.tsne_samples, len(feats))
    idx = np.random.choice(len(feats), n, replace=False)
    feats, labels = feats[idx], labels[idx]

    print(f"[t-SNE] Running on {n} samples...")
    emb = TSNE(n_components=2, perplexity=30,
           max_iter=1000, random_state=42).fit_transform(feats)

    fig, ax = plt.subplots(figsize=(12, 10))
    sc = ax.scatter(emb[:, 0], emb[:, 1], c=labels,
                    cmap="nipy_spectral", s=8, alpha=0.7)
    plt.colorbar(sc, ax=ax, label="Class")
    ax.set_title("t-SNE of Geometry-SSL Representations", fontsize=14)
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[t-SNE] Saved -> {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--mode", type=str, default="all",
                        choices=["linear", "knn", "tsne", "all"])
    args   = parser.parse_args()
    device = cfg.device

    # Build model
    encoder   = DGCNN(k=cfg.k_neighbors,
                      emb_dims=cfg.emb_dims,
                      dropout=0.0)
    projector = ProjectionHead(input_dim=cfg.emb_dims,
                               hidden_dim=cfg.proj_hidden_dim,
                               output_dim=cfg.proj_output_dim)
    model     = SSLModel(encoder, projector).to(device)

    # Load checkpoint
    print(f"[Eval] Loading: {args.checkpoint}")
    ckpt  = torch.load(args.checkpoint, map_location=device)
    state = ckpt["model_state"]

    # Strip DataParallel prefix if present
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state)
    print(f"[Eval] Loaded epoch {ckpt.get('epoch', '?')}")

    # Datasets
    tr_ds = ModelNet40Eval(cfg.data_root, "train", cfg.num_points)
    te_ds = ModelNet40Eval(cfg.data_root, "test",  cfg.num_points)
    tr_ld = DataLoader(tr_ds, cfg.eval_batch_size,
                       shuffle=False, num_workers=cfg.num_workers)
    te_ld = DataLoader(te_ds, cfg.eval_batch_size,
                       shuffle=False, num_workers=cfg.num_workers)

    results = {}

    if args.mode in ("linear", "all"):
        results["linear_acc"] = linear_evaluation(
            model, tr_ld, te_ld, device)

    if args.mode in ("knn", "all"):
        results["knn_acc"] = knn_evaluation(
            model, tr_ld, te_ld, device)

    if args.mode in ("tsne", "all"):
        tsne_visualization(model, te_ld, device)

    print("\n" + "=" * 40)
    print("  RESULTS")
    print("=" * 40)
    for k, v in results.items():
        print(f"  {k:20s}: {v:.2f}%")
    print("=" * 40)


if __name__ == "__main__":
    main()