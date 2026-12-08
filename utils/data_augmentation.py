import torch

def random_mask(x, channel_mask_prob=0.1, timestep_mask_prob=0.1, chunk_size=10, cycle_mask_prob=0.1):
    # x: [B, N_in, C, T]
    B, N, C, T = x .shape
    mask = torch.ones_like(x)
    # Mask cycle
    if cycle_mask_prob > 0:
        for cycle in range(N):
            if torch.rand(1).item() < cycle_mask_prob:
                mask[:, cycle, :, :] = 0

    # Mask channels
    if channel_mask_prob > 0:
        for channel in range(C):
            if torch.rand(1).item() < channel_mask_prob:
                mask[:, :, channel, :] = 0
    # Mask time steps
    if timestep_mask_prob > 0 and chunk_size > 0:
        seq_len = T
        for _ in range(N):  # for each cycle
            if torch.rand(1).item() < timestep_mask_prob:
                # Randomly select chunk start
                start = torch.randint(0, seq_len - chunk_size + 1, (1,)).item()
                mask[:, :, :, start:start+chunk_size] = 0
    return x * mask

def random_crop(x, crop_ratio=0.7):
    B, N, C, T = x.shape
    crop_T = int(T * crop_ratio)
    start = torch.randint(0, T - crop_T + 1, (1,)).item()
    cropped = x[:, :, :, start:start+crop_T]

    # resize back to original T
    cropped = torch.nn.functional.interpolate(
        cropped.reshape(B*N, C, crop_T),
        size=T,
        mode="linear",
        align_corners=False
    ).reshape(B, N, C, T)

    return cropped

def channel_dropout(x, p=0.3):
    B, N, C, T = x.shape
    mask = (torch.rand(B, 1, C, 1, device=x.device) > p).float()
    return x * mask


import numpy as np
from scipy.ndimage import gaussian_filter1d
def small_angle_offset(x, max_offset=0.05):
    if isinstance(x, torch.Tensor):
        # (B, N, C, T) → offset par canal
        offset = torch.empty(x.shape[0], 1, x.shape[2], 1,
                             device=x.device).uniform_(-max_offset, max_offset)
        return x + offset
    else:
        # (N, C, T)
        offset = np.random.uniform(-max_offset, max_offset, size=(1, x.shape[1], 1))
        return x + offset


def scaling(x, sigma=0.05):
    if isinstance(x, torch.Tensor):
        # (B, N, C, T) → scale par canal
        scales = torch.empty(x.shape[0], 1, x.shape[2], 1,
                             device=x.device).uniform_(1 - sigma, 1 + sigma)
        return x * scales
    else:
        scales = np.random.uniform(1 - sigma, 1 + sigma, size=(1, x.shape[1], 1))
        return x * scales


def smooth_noise(x, noise_std=0.02, smooth_sigma=5.0):
    if isinstance(x, torch.Tensor):
        # (B, N, C, T)
        B, N, C, T = x.shape
        noise = torch.randn_like(x) * noise_std

        kernel_size = int(6 * smooth_sigma) | 1
        kernel_np   = gaussian_filter1d(np.eye(kernel_size)[kernel_size // 2], smooth_sigma)
        kernel      = torch.tensor(kernel_np, dtype=x.dtype, device=x.device)
        kernel_2d   = kernel.view(1, 1, -1)

        # Aplatir B*N*C pour la conv1d
        noise_flat   = noise.reshape(B * N * C, 1, T)
        noise_smooth = torch.nn.functional.conv1d(noise_flat, kernel_2d,
                                padding=kernel_size // 2)[:, 0, :T]
        return x + noise_smooth.reshape(B, N, C, T)
    else:
        noise = np.random.normal(0, noise_std, size=x.shape)
        noise = gaussian_filter1d(noise, sigma=smooth_sigma, axis=2)
        return x + noise


def time_warp(x, max_warp=0.05):
    if isinstance(x, torch.Tensor):
        # (B, N, C, T) → repasser par numpy
        x_np   = x.cpu().numpy()
        result = _time_warp_numpy(x_np, max_warp=max_warp)
        return torch.from_numpy(result).to(x.device)
    else:
        return _time_warp_numpy(x, max_warp=max_warp)


def _time_warp_numpy(x, max_warp=0.05):
    """Gère (N, C, T) et (B, N, C, T)."""
    is_batched = x.ndim == 4
    if not is_batched:
        x = x[np.newaxis]              # → (1, N, C, T)

    B, N, C, T = x.shape
    warp       = np.random.uniform(1 - max_warp, 1 + max_warp)
    T_warped   = max(int(T * warp), 2)
    t_orig     = np.linspace(0, 1, T)
    t_warped   = np.linspace(0, 1, T_warped)
    t_resamp   = np.linspace(0, 1, T)
    x_out      = np.zeros_like(x)

    for b in range(B):
        for n in range(N):
            for c in range(C):
                warped           = np.interp(t_warped, t_orig, x[b, n, c])
                x_out[b, n, c]  = np.interp(t_resamp, t_warped, warped)

    return x_out[0] if not is_batched else x_out


def cycle_mixup(x, alpha=0.15):
    if isinstance(x, torch.Tensor):
        # (B, N, C, T) → mixup sur la dim N (cycles)
        B, N, C, T = x.shape
        if N < 2:
            return x
        lam  = np.random.uniform(1 - alpha, 1.0)
        perm = torch.randperm(N, device=x.device)
        return lam * x + (1 - lam) * x[:, perm]
    else:
        # (N, C, T)
        N = x.shape[0]
        if N < 2:
            return x
        lam  = np.random.uniform(1 - alpha, 1.0)
        perm = np.random.permutation(N)
        return lam * x + (1 - lam) * x[perm]

# ── Pipeline d'augmentation combinée ──────────────────────────────────────
AUGMENTATIONS = [
    ("small_angle_offset", small_angle_offset, {"max_offset": 0.4}),
    ("scaling",            scaling,            {"sigma": 0.4}),
    ("smooth_noise",       smooth_noise,       {"noise_std": 0.4, "smooth_sigma": 5.0}),
    ("time_warp",          time_warp,          {"max_warp": 0.3}),
    ("cycle_mixup",        cycle_mixup,        {"alpha": 0.25}),
]
from utils.gps_utils import compute_gps
def apply_random_augmentation_gps_aware(kin, features, x_ref_feat,
                                          old_gps_mean,
                                          delta_threshold,
                                          direction="above",  # "above" ou "below"
                                          n_augments=2):
    """
    direction="above" : delta_aug > delta_threshold  (aggravation)
    direction="below" : delta_aug < delta_threshold  (amélioration extreme)
    """
    for _ in range(100):
        kin_aug = kin.copy()
        chosen  = np.random.choice(len(AUGMENTATIONS), size=n_augments, replace=False)
        for idx in chosen:
            name, fn, kwargs = AUGMENTATIONS[idx]
            kin_aug[:, features] = fn(kin_aug[:, features], **kwargs)

        gps_aug   = float(np.mean(np.asarray(
            compute_gps(torch.from_numpy(kin_aug[:, features]), x_ref_feat)
        )))
        delta_aug = gps_aug - old_gps_mean

        if direction == "above" and delta_aug > delta_threshold:
            return kin_aug, gps_aug
        elif direction == "below" and delta_aug < delta_threshold:
            return kin_aug, gps_aug

    # Fallback
    return kin.copy(), float(np.mean(np.asarray(
        compute_gps(torch.from_numpy(kin[:, features]), x_ref_feat)
    )))


import matplotlib.pyplot as plt
def plot_augmented_vs_original(kin_orig, kin_aug, session_id, side,
                                features, x_ref,
                                joint_names=None,
                                save_dir="plots/augmentation",
                                n_cols=3):
    import os, math
    os.makedirs(save_dir, exist_ok=True)

    n_joints = kin_orig.shape[1]
    t_axis   = np.linspace(0, 100, kin_orig.shape[2])

    # x_ref : (n_joints_raw, T) → restreindre aux features utilisées
    x_ref_feat = x_ref[features] if x_ref is not None else None  # (n_joints, T)
    # Normaliser l'axe temporel de la référence
    if x_ref_feat is not None:
        t_ref = np.linspace(0, 100, x_ref_feat.shape[1])

    n_rows = math.ceil(n_joints / n_cols)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(5 * n_cols, 3 * n_rows),
        sharex=True
    )
    axes_flat = np.array(axes).flatten()

    fig.suptitle(
        f"Original vs Augmenté — {session_id} ({side})\n"
        f"{kin_orig.shape[0]} cycles",
        fontsize=12, fontweight="bold"
    )

    for j in range(n_joints):
        ax   = axes_flat[j]
        name = (joint_names[j] if joint_names and j < len(joint_names)
                else f"Joint {j}")

        # Cycles originaux
        for i in range(kin_orig.shape[0]):
            ax.plot(t_axis, kin_orig[i, j],
                    color="#90CAF9", alpha=0.7, linewidth=0.8, zorder=1)

        # Cycles augmentés
        for i in range(kin_aug.shape[0]):
            ax.plot(t_axis, kin_aug[i, j],
                    color="#EF9A9A", alpha=0.7, linewidth=0.8, zorder=2)

        # Moyennes
        ax.plot(t_axis, kin_orig[:, j].mean(axis=0),
                color="#1565C0", linewidth=2.0, zorder=3, label="Moy. originale")
        ax.plot(t_axis, kin_aug[:, j].mean(axis=0),
                color="#C62828", linewidth=2.0, zorder=4, label="Moy. augmentée")

        # Différence entre moyennes
        ax.fill_between(
            t_axis,
            kin_orig[:, j].mean(axis=0),
            kin_aug[:, j].mean(axis=0),
            alpha=0.15, color="purple", zorder=0, label="Δ moyen"
        )

        # ── Référence x_ref ───────────────────────────────────────────
        if x_ref_feat is not None:
            ax.plot(t_ref, x_ref_feat[j],
                    color="#2E7D32", linewidth=2.0, linestyle="--",
                    zorder=5, label="Référence")

        ax.set_title(name, fontsize=9)
        ax.set_xlim(0, 100)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=7)

        if j == 0:
            ax.legend(fontsize=7, loc="upper right")
        if j % n_cols == 0:
            ax.set_ylabel("°", fontsize=8)
        if j >= n_joints - n_cols:
            ax.set_xlabel("Cycle %", fontsize=8)

    for j in range(n_joints, len(axes_flat)):
        axes_flat[j].set_visible(False)

    plt.tight_layout()
    out_path = os.path.join(save_dir, f"aug_{side}_{session_id}.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)