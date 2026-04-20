# config.py
import torch

class Config:

    # DEVICE
    device              = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # DATA
    data_root           = "./data/modelnet40_ply_hdf5_2048"
    num_points          = 1024
    num_classes         = 40
    num_workers         = 4

    # AUGMENTATION
    aug_rotation_range  = 0.4
    aug_jitter_std      = 0.01
    aug_jitter_clip     = 0.02
    aug_scale_low       = 0.8
    aug_scale_high      = 1.25
    aug_dropout_ratio   = 0.1

    # ENCODER
    k_neighbors         = 20
    emb_dims            = 1024
    dropout_rate        = 0.5

    # PROJECTION HEAD
    proj_hidden_dim     = 512
    proj_output_dim     = 128

    # LOCAL GEOMETRY
    k_local             = 10
    local_loss_weight   = 0.5
    local_sample_size   = 512

    # TRAINING
    batch_size          = 16
    num_epochs          = 250
    learning_rate       = 1e-3
    weight_decay        = 1e-4
    warmup_epochs       = 10

    # LOSS
    temperature         = 0.07

    # CHECKPOINTS & LOGGING
    checkpoint_dir      = "./checkpoints"
    log_dir             = "./logs"
    save_every          = 10
    resume_checkpoint   = None

    # EVALUATION
    eval_batch_size     = 32
    tsne_samples        = 500

cfg = Config()