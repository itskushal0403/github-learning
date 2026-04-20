# test_pipeline.py
# Run: python test_pipeline.py

import numpy as np
import torch

from config import cfg
from models import DGCNN, ProjectionHead, SSLModel
from utils import PointCloudAugmentation, CombinedLoss
from utils.knn_graph import knn, get_graph_feature, extract_local_structure


def test():
    device = cfg.device
    print(f"\n{'='*55}")
    print(f"  Geometry-SSL  Pipeline Smoke Test")
    print(f"  Device : {device}")
    if device.type == "cuda":
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}  : {torch.cuda.get_device_name(i)}")
    print(f"{'='*55}\n")

    B = 4
    N = cfg.num_points

    orig  = torch.randn(B, N, 3).to(device)
    view1 = torch.randn(B, N, 3).to(device)
    view2 = torch.randn(B, N, 3).to(device)

    # 1 — KNN
    print("[1] KNN graph...")
    idx = knn(orig, cfg.k_neighbors)
    assert idx.shape == (B, N, cfg.k_neighbors), f"Bad shape: {idx.shape}"
    print(f"    knn:              {idx.shape}  OK")

    feat = get_graph_feature(orig.transpose(2, 1), cfg.k_neighbors)
    assert feat.shape == (B, 6, N, cfg.k_neighbors)
    print(f"    get_graph_feature:{feat.shape}  OK")

    # 2 — Local structure
    print("\n[2] Local structure...")
    desc = extract_local_structure(orig, cfg.k_local)
    assert desc.shape == (B, N, cfg.k_local * 3), f"Bad shape: {desc.shape}"
    print(f"    local_desc:       {desc.shape}  OK")

    # 3 — Model forward
    print("\n[3] Model forward...")
    encoder   = DGCNN(k=cfg.k_neighbors,
                      emb_dims=cfg.emb_dims,
                      dropout=0.0).to(device)
    projector = ProjectionHead(input_dim=cfg.emb_dims,
                               hidden_dim=cfg.proj_hidden_dim,
                               output_dim=cfg.proj_output_dim).to(device)
    model     = SSLModel(encoder, projector).to(device)

    h1, z1 = model(view1)
    h2, z2 = model(view2)
    assert h1.shape == (B, cfg.emb_dims)
    assert z1.shape == (B, cfg.proj_output_dim)
    print(f"    encoder h:        {h1.shape}  OK")
    print(f"    projector z:      {z1.shape}  OK")

    # 4 — Loss
    print("\n[4] Combined loss...")
    criterion = CombinedLoss()
    loss, l_g, l_l = criterion(z1, z2, orig, view1, view2)
    assert loss.item() > 0
    print(f"    total  : {loss.item():.4f}  OK")
    print(f"    global : {l_g.item():.4f}  OK")
    print(f"    local  : {l_l.item():.4f}  OK")

    # 5 — Backward
    print("\n[5] Backward pass...")
    loss.backward()
    grads = [p.grad.norm().item()
             for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    print(f"    Gradients on {len(grads)} tensors  OK")

    # 6 — Augmentation
    print("\n[6] Augmentation...")
    aug = PointCloudAugmentation()
    pts = np.random.randn(N, 3).astype(np.float32)
    v1  = aug(pts.copy())
    v2  = aug(pts.copy())
    assert v1.shape == (N, 3)
    assert not np.allclose(v1, v2)
    print(f"    Two views differ  OK")

    if device.type == "cuda":
        mem = torch.cuda.max_memory_allocated() / 1024 ** 2
        print(f"\n    Peak GPU memory: {mem:.1f} MB")

    print(f"\n{'='*55}")
    print(f"  ALL TESTS PASSED")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    test()