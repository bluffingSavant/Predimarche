"""
delta_gps_pipeline.py
Pipeline utilities for GPS delta prediction:
encoding, loss, metrics, validation, plotting, and cross-validation splits.

Author: Ilias Maoudj
Date: January 2026
"""
import os
import csv
import inspect
import logging
import joblib

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix, multilabel_confusion_matrix,
    classification_report, roc_curve, RocCurveDisplay,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from torchmetrics.classification import MulticlassAUROC, BinaryAUROC
from torch.utils.data import DataLoader

from utils.loss_utils import SoftLoss
from utils.tabular_utils import NUMERICAL, NUMERICAL_ZERO_IGNORED, ORDINAL, BINARY, CATEGORICAL
from utils.pipeline_config import (
    CATEGORY_BITS,
    CATEGORY_COLORS,
    ETIOLOGIES,
    EXCLUDED_BASE,
    EXCLUDED_SIDE,
    FEATURE_TYPE_MAP,
    TABULAR_KEY_CATEGORY_PATTERNS,
    apply_tabular_category_filter,
    categorize_feature_key as categorize_feature_key_shared,
    decode_categories,
    get_key_categories,
    get_tabular_feature_type_id,
    normalize_category_list,
)

# ============================================================
# TABULAR FEATURE TYPE UTILITIES
# ============================================================
def _normalize_category_list(categories):
    return normalize_category_list(categories)


def _get_key_categories(key: str):
    return get_key_categories(key)


def _apply_tabular_category_filter(keys, include_categories):
    return apply_tabular_category_filter(keys, include_categories=include_categories)


def _resolve_type_id(key: str) -> int:
    """Compatibility wrapper around the shared tabular feature typing helper."""
    return get_tabular_feature_type_id(key)


def build_type_ids(dataset, hparams: dict, missing_threshold: float = 0.5):
    """Build feature type ID list from dataset keys, dynamically filtering based on 
    missing value threshold and optional category selection.

    Supported hparams:
        tabular_include_categories: str or list of category names to keep.
        tabular_exclude_categories: str or list of category names to drop.

    Available categories: force, angle, pst, fonctionnel, spasticity, metadata
    """
    dummy = dataset._get_session_by_idx(0)
    stats = dataset.tabular_stats
    # Get raw keys (before filtering)
    left_keys = sorted(k for k in dummy["left"] if k not in EXCLUDED_SIDE and not k.endswith("_lengths"))
    right_keys = sorted(k for k in dummy["right"] if k not in EXCLUDED_SIDE and not k.endswith("_lengths"))
    base_keys = sorted(k for k in dummy["base_info"] if k not in EXCLUDED_BASE)

    # Filter keys based on missing value threshold
    left_keys = get_valid_tabular_keys(stats, left_keys, missing_threshold)
    right_keys = get_valid_tabular_keys(stats, right_keys, missing_threshold)
    base_keys = get_valid_tabular_keys(stats, base_keys, missing_threshold)

    # Filter keys by category if requested in hparams
    include_categories = hparams.get("tabular_include_categories")
    active_patterns = list(decode_categories(include_categories).keys())
    left_keys = _apply_tabular_category_filter(left_keys, active_patterns)
    right_keys = _apply_tabular_category_filter(right_keys, active_patterns)
    base_keys = _apply_tabular_category_filter(base_keys, active_patterns)
    logging.info(
        f"Tabular category filtering: include={active_patterns}"
    )

    if hparams.get("tabular_data") == 1:
        side_keys = left_keys  # Use common keys for both sides to ensure same dimensions
    else:
        side_keys = left_keys + right_keys
    all_keys = base_keys + side_keys
    type_ids = [_resolve_type_id(k) for k in all_keys]

    logging.info(f"Built type IDs with missing threshold {missing_threshold}: {len(type_ids)} features (base: {len(base_keys)}, left: {len(left_keys)}, right: {len(right_keys)})")
    #logging.info(f"Base keys: {base_keys}")
    #logging.info(f"Left keys: {left_keys}")
    #logging.info(f"Right keys: {right_keys}")

    if hparams.get("plot_missing_analysis", False):
        plot_missingness_analysis(dataset.tabular_stats, save_path="missing_analysis")
        # Output key → type_id mapping
        os.makedirs("missing_analysis", exist_ok=True)
        with open("missing_analysis/type_ids.txt", "w") as f:
            f.write(f"{'Key':<40} {'Type ID'}\n")
            f.write("-" * 50 + "\n")
            for key, tid in zip(all_keys, type_ids):
                f.write(f"{key:<40} {tid}\n")
        logging.info("Type IDs written to missing_analysis/type_ids.txt")
    return type_ids, left_keys, right_keys, base_keys

from example.models.tabular_encoding import TabularEncoder, TabularMLPMeanBaseline, TabularBaseline
def init_tab_encoder_types(dataset, models: dict, hparams: dict, device, missing_threshold: float = 0.5) -> dict:
    """
    Attach type IDs and type embedding to the tabular encoder.
    Returns updated models dict.
    """
    type_ids, left_keys, right_keys, base_keys = build_type_ids(dataset, hparams, missing_threshold)
    if isinstance(models["tab_encoder"], TabularEncoder):
        models["tab_encoder"].tab_dim = len(type_ids)
        models["tab_encoder"].type_ids = type_ids
        models["tab_encoder"].feature_type_emb = torch.nn.Embedding(5, hparams["d_tab"]).to(device)
    elif isinstance(models["tab_encoder"], TabularBaseline):
        models["tab_encoder"].feature_emb = torch.nn.Embedding(len(type_ids), hparams["d_tab"]).to(device)
    elif isinstance(models["tab_encoder"], TabularMLPMeanBaseline): 
        models["tab_encoder"].input_layer = torch.nn.Linear(len(type_ids), hparams["d_tab"])
    else:
        logging.warning("Tabular encoder type does not support dynamic type ID assignment.")
    print(f"Tabular encoder initialized with {len(type_ids)} features (base: {len(base_keys)}, left: {len(left_keys)}, right: {len(right_keys)})")
    print(f"Left keys: {left_keys}")
    print(f"Right keys: {right_keys}")
    print(f"Base keys: {base_keys}")
    return models, (left_keys, right_keys, base_keys)

def categorize_feature_key(feature_key, patterns=TABULAR_KEY_CATEGORY_PATTERNS):
    """Compatibility wrapper for the shared feature-key categorization helper."""
    return categorize_feature_key_shared(feature_key, patterns=patterns)


FEATURE_TYPE_NAMES = {
    0: "Numerical",
    1: "Numerical (zero ignored)",
    2: "Ordinal",
    3: "Binary",
    4: "Categorical",
    -1: "Unknown",
}


def resolve_feature_mode(hparams: dict) -> str:
    """Resolve and validate which input modality the model may use."""
    feature_mode = hparams.get("feature_mode")
    if feature_mode is None:
        feature_mode = (
            "hybrid" if int(hparams.get("tabular_data", 0)) != 0
            else "kinematics_only"
        )
    if feature_mode not in {"kinematics_only", "hybrid", "tabular_only"}:
        raise ValueError(
            f"Unsupported feature_mode: {feature_mode!r}. Choose "
            "'kinematics_only', 'hybrid', or 'tabular_only'."
        )
    if feature_mode == "tabular_only" and int(hparams.get("tabular_data", 0)) == 0:
        raise ValueError(
            "feature_mode='tabular_only' requires tabular_data to be 1 or 2."
        )
    if feature_mode == "hybrid" and int(hparams.get("tabular_data", 0)) == 0:
        raise ValueError(
            "feature_mode='hybrid' requires tabular_data to be 1 or 2; "
            "use 'kinematics_only' to disable tabular inputs."
        )
    if hparams.get("kin_only_then_tabular", False) and feature_mode != "hybrid":
        raise ValueError(
            "kin_only_then_tabular can only be used with feature_mode='hybrid'."
        )
    return feature_mode


def get_feature_type_name(feature_key):
    """Return the human-readable encoder type for a feature key."""
    return FEATURE_TYPE_NAMES.get(_resolve_type_id(feature_key), "Unknown")


def plot_missingness_analysis(stats: dict,
                             thresholds: np.ndarray = None,
                             save_path: str = None,
                             export_csv: bool = True):
    """
    Plot:
    1. Number of features vs missing threshold
    2. Histogram of feature missing ratios

    + Export CSV with feature drop thresholds

    Args:
        stats: dataset.tabular_stats
        thresholds: array of thresholds (default linspace 0→1)
        save_path: optional path prefix to save figures
        export_csv: whether to export CSV
    """

    if thresholds is None:
        thresholds = np.linspace(0, 1, 50)

    # 🔹 Extract valid keys
    all_keys = [k for k in stats if "pct_missing" in stats[k]]

    # 🔹 Compute missing ratios
    missing_ratios = {
        k: stats[k]["pct_missing"] / 100.0
        for k in all_keys
    }

    # 🔹 Compute feature count vs threshold
    counts = []
    for t in thresholds:
        valid = [k for k in all_keys if missing_ratios[k] < t]
        counts.append(len(valid))


    # =========================
    # Plot 1
    # =========================
    plt.figure()
    plt.plot(thresholds, counts)
    plt.grid(True)
    plt.xticks(np.linspace(0, 1, 21), rotation=45)
    plt.xlabel("Missing threshold")
    plt.ylabel("Number of selected features")
    plt.title("Feature count vs missing threshold")

    if save_path:
        plt.savefig(f"{save_path}_count_vs_threshold.png", bbox_inches="tight")
    else:
        plt.show()

    # =========================
    # Plot 2
    # =========================
    plt.figure()
    plt.hist(list(missing_ratios.values()), bins=20)
    plt.xlabel("Missing ratio")
    plt.ylabel("Number of features")
    plt.title("Distribution of feature missingness")

    if save_path:
        plt.savefig(f"{save_path}_missing_hist.png", bbox_inches="tight")
    else:
        plt.show()

    # =========================
    # Per-key missing data statistics CSV
    # =========================
    if export_csv and save_path:
        # Create per-key statistics
        per_key_stats = []
        for key in sorted(all_keys):
            if "session_id" in key or "traitements_details" in key:
                continue  # Skip these keys
            pct_missing = stats[key].get("pct_missing", 0.0)
            per_key_stats.append({
                "feature_key": key,
                "category": categorize_feature_key(key),
                "type": get_feature_type_name(key),
                "pct_missing": round(pct_missing, 2),
                "pct_available": round(100.0 - pct_missing, 2),
            })
        
        # Sort by percentage missing (descending)
        per_key_stats_sorted = sorted(per_key_stats, key=lambda x: x["pct_missing"], reverse=True)
        
        # Export to CSV
        per_key_csv_path = f"{save_path}_per_key_missing_stats.csv"
        with open(per_key_csv_path, mode="w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "feature_key", "category", "type",
                    "pct_missing", "pct_available",
                ],
            )
            writer.writeheader()
            writer.writerows(per_key_stats_sorted)
        logging.info(f"Per-key missing statistics saved to {per_key_csv_path}")
        
        # Create bar plot sorted by percentage missing
        fig, ax = plt.subplots(figsize=(14, 10))
        keys_sorted = [s["feature_key"] for s in per_key_stats_sorted]
        pct_missing_sorted = [s["pct_missing"] for s in per_key_stats_sorted]
        categories_sorted = [s["category"] for s in per_key_stats_sorted]
        types_sorted = [s["type"] for s in per_key_stats_sorted]

        colors = [CATEGORY_COLORS[cat] for cat in categories_sorted]

        ax.barh(range(len(keys_sorted)), pct_missing_sorted, color=colors)
        ax.set_yticks(range(len(keys_sorted)))
        ax.set_yticklabels(keys_sorted, fontsize=8)
        ax.set_ylim(-0.5, len(keys_sorted) - 0.5)
        ax.set_xlabel("Percentage Missing (%)", fontsize=12)
        ax.set_title("Missing Data Percentage per Feature (sorted)", fontsize=14, pad=12)
        ax.grid(alpha=0.3, axis="x")

        # Add percentage labels on bars
        for i, v in enumerate(pct_missing_sorted):
            ax.text(v + 1, i, f"{v:.1f}%", va="center", fontsize=7)
            ax.text(
                max(pct_missing_sorted) + 8,
                i,
                categories_sorted[i],
                va="center",
                fontsize=8,
            )
            ax.text(
                max(pct_missing_sorted) + 25,
                i,
                types_sorted[i],
                va="center",
                fontsize=8,
            )

        ax.set_xlim(right=max(pct_missing_sorted) + 60)

        # Légende par catégorie (uniquement les catégories présentes)
        present_categories = [c for c in list(CATEGORY_COLORS.keys()) if c in set(categories_sorted)]
        legend_handles = [
            plt.Rectangle((0, 0), 1, 1, color=CATEGORY_COLORS[cat]) for cat in present_categories
        ]
        ax.legend(legend_handles, present_categories, loc="upper right",
                  fontsize=15, title="Catégorie", title_fontsize=18)

        plt.tight_layout()
        fig.savefig(f"{save_path}_per_key_missing_stats.png", dpi=150, bbox_inches="tight")
        plt.close()
        logging.info(f"Per-key missing statistics plot saved to {save_path}_per_key_missing_stats.png")

    # =========================
    # CSV export
    # =========================
    if export_csv:
        csv_path = f"{save_path}_feature_drop_thresholds.csv" if save_path else "feature_drop_thresholds.csv"
        with open(csv_path, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["feature", "missing_ratio"])
            for k in sorted(all_keys):
                r = missing_ratios[k]
                writer.writerow([k, r])

    return {
        "thresholds": thresholds,
        "counts": counts,
        "missing_ratios": missing_ratios
    }
# ============================================================
# DATA & TRAINING UTILITIES
# ============================================================
def _pad_to_max_length(tensors: list, pad_dim: int = 1, pad_value: float = 0) -> list:
    """
    Pad all tensors to the maximum length along the specified dimension.
    Returns list of padded tensors.
    """
    if not tensors:
        return tensors
    max_len = max(t.shape[pad_dim] for t in tensors)
    padded = []
    for t in tensors:
        if t.shape[pad_dim] == max_len:
            padded.append(t)
            continue
        pad_shape = list(t.shape)
        pad_shape[pad_dim] = max_len - t.shape[pad_dim]
        padded.append(torch.cat([t, torch.full(pad_shape, pad_value, dtype=t.dtype, device=t.device)], dim=pad_dim))
    return padded


def compute_class_weights(train_pairs_all: list, hparams: dict) -> np.ndarray:
    """
    Compute class weights for balancing based on class distribution in training pairs.
    Returns normalized weight array.
    """
    class_counts = side_distribution(train_pairs_all, hparams)
    weights = 1.0 / np.array(list(class_counts.values()))
    return weights

def side_distribution(pairs: list, hparams: dict) -> dict:
    """
    Compute class distribution from pairs (both left and right sides).
    Returns dict mapping class index to count.
    """
    side_labels = []
    for p in pairs:
        side_labels.append(gps_to_label(p["left_deltagps"],  hparams))
        side_labels.append(gps_to_label(p["right_deltagps"], hparams))
    return dict(zip(*np.unique(side_labels, return_counts=True)))


def _freeze_encoder(models: dict, freeze: bool) -> None:
    """
    Freeze or unfreeze the encoder's parameters.
    """
    for param in models["encoder"].parameters():
        param.requires_grad = not freeze


def build_optimizer(models, hparams, mode="scratch") -> torch.optim.Optimizer:
    """
    Build AdamW optimizer with different learning rates per module.
    """
    encoder_lr = float(hparams["encoder_lr"]) * 0.1 if mode=="finetuning" else float(hparams["encoder_lr"])
    kin_film_lr = float(hparams["kin_film_lr"]) * 0.1 if mode=="finetuning" else float(hparams["kin_film_lr"])
    param_groups = [
        {"params": models["encoder"].parameters(),          "lr": encoder_lr, "weight_decay": 1e-2},
        {"params": models["tab_encoder"].parameters(),      "lr": float(hparams["tabular_lr"]), "weight_decay": 1e-2},
        {"params": models["film_condition"].parameters(),   "lr": kin_film_lr,    "weight_decay": 1e-2},
        {"params": models["tabular_film_module"].parameters(), "lr": float(hparams["tab_film_lr"]), "weight_decay": 1e-2},
        {"params": models["cls"].parameters(),              "lr": float(hparams["cls_lr"]),     "weight_decay": 5e-2},
        {"params": models["reg"].parameters(),              "lr": float(hparams["reg_lr"]),     "weight_decay": 1e-2},
    ]
    if "kin_only_cls" in models:
        param_groups.append({"params": models["kin_only_cls"].parameters(), "lr": float(hparams["cls_lr"]), "weight_decay": 5e-2})
    return torch.optim.AdamW(param_groups)


def build_scheduler(optimizer: torch.optim.Optimizer, train_loader, hparams: dict) -> torch.optim.lr_scheduler._LRScheduler:
    """
    Build CosineAnnealingLR scheduler.
    """
    from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

    return ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=int(hparams["patience"])//2,
        min_lr=1e-7
    )



# ============================================================
# LABEL UTILITIES
# ============================================================
def gps_to_label(y, hparams):
    """Convert a scalar GPS delta value to a class index (0, 1, or 2)."""
    low, high = float(hparams["low"]), float(hparams["high"])
    if hparams["num_classes"] == 2:
        return int(y >= low)
    if y < low:
        return 0
    if y > high:
        return 2
    return 1


def compute_labels_from_gps(delta_gps, delta_gps_std, hparams, device):
    """
    Convert GPS delta mean and std to class labels and rounded tensors.

    Returns a dict with keys: 'labels', 'mean_delta', 'std_delta'.
    """
    def to_tensor(x):
        if isinstance(x, torch.Tensor):
            return x.detach().clone().to(dtype=torch.float32)
        return torch.tensor(x, dtype=torch.float32)

    mean_delta = torch.round(to_tensor(delta_gps),     decimals=3).to(device)
    std_delta  = torch.round(to_tensor(delta_gps_std), decimals=3).to(device)
    labels     = torch.zeros_like(mean_delta, dtype=torch.long)

    low, high = float(hparams["low"]), float(hparams["high"])
    if hparams["num_classes"] == 2:
        labels[mean_delta >= low] = 1
    else:
        labels[mean_delta >= low] = 1
        labels[mean_delta >  high] = 2
    if hparams["soft_labels"]:
        labels = torch.sigmoid(1 * (mean_delta - low))
    return {"labels": labels, "mean_delta": mean_delta, "std_delta": std_delta}

# ============================================================
# TABULAR NORMALIZATION
# ============================================================
def normalize_tabular(tabular: torch.Tensor, keys: list, stats: dict) -> torch.Tensor:
    """
    Z-normalize numerical features and min-max scale ordinal features in-place.
    Missing values (zeros for numerical, out-of-range for ordinal) are replaced
    with NaN during computation, then filled with -999 as a sentinel value.
    """
    if tabular is None:
        return None
    for i, key in enumerate(keys):
        key_stats = stats.get(key)
        if key_stats is None:
            continue

        is_numerical = (
            any(e in key for e in NUMERICAL)
            or any(e in key for e in NUMERICAL_ZERO_IGNORED)
        )
        if is_numerical:
            tabular[:, i] = torch.where(
                tabular[:, i] == 0.0, torch.tensor(float("nan")), tabular[:, i]
            )
            mean, std = key_stats["mean"], key_stats["std"]
            tabular[:, i] = (tabular[:, i] - mean) / std if std != 0 else float("nan")
        elif any(e in key for e in ORDINAL):
            lo, hi = key_stats["min"], key_stats["max"]
            tabular[:, i] = (tabular[:, i] - lo) / (hi - lo) if (hi - lo) != 0 else float("nan")

    tabular = torch.where(torch.isnan(tabular), torch.tensor(-999.0), tabular)
    return tabular


# ============================================================
# ENCODING
# ============================================================
def get_valid_tabular_keys(stats: dict, keys: list,
                            missing_threshold: float = 0.5) -> list:
    """
    Return only keys whose missing-value rate is below the given threshold.

    Note: filtering is currently bypassed (returns all keys). Uncomment the
    return statement inside the loop to re-enable dynamic exclusion.
    """
    valid = []
    for key in keys:
        key_stats = stats.get(key)
        if key_stats is None:
            continue
        pct_missing = key_stats.get("pct_missing", 0.0) / 100.0
        if pct_missing < missing_threshold:
            valid.append(key)
        else: 
            pass
    return valid

def _stack_side_tabular(curr: dict, left_keys: list, right_keys: list, device) -> torch.Tensor:
    """
    Stack left and/or right tabular feature tensors along the feature dimension.
    Pass None for a side to skip it.
    """
    left_vals  = [curr["left"][k]  for k in left_keys]  if left_keys  else []
    right_vals = [curr["right"][k] for k in right_keys] if right_keys else []

    if left_keys and right_keys:
        return torch.cat(
            [torch.stack(left_vals, dim=1), torch.stack(right_vals, dim=1)], dim=1
        ).to(device)
    if left_keys:
        return torch.stack(left_vals, dim=1).to(device)
    if right_keys:
        return torch.stack(right_vals, dim=1).to(device)
    else:
        return None
        #raise ValueError("At least one of left_keys or right_keys must be provided when tabular data is enabled.")
    


def prepare_newencoding(batch, device, dataset, hparams, keys, side="left") -> dict:
    """
    Prepare all model inputs for a single side (left or right) from a batch:
      - z-normalised kinematics tensor
      - pre/post masks (cycle counts)
      - normalised tabular features (side-specific + base)
      - GPS delta labels, mean, and std
    """
    curr, nxt = batch["current"], batch["next"]
    x         = curr[side][f"{side}_kinematics"].to(device)
    pre_mask  = curr[side][f"{side}_kinematics_count"].to(device)
    post_mask = nxt[side][f"{side}_kinematics_count"].to(device)

    # Kinematics z-normalisation
    kin_stats = dataset.kin_stats_left if side == "left" else dataset.kin_stats_right
    if kin_stats:
        mean_k = kin_stats["mean"].to(device)
        std_k  = kin_stats["std"].to(device)
        x = ((x - mean_k[None, None, :, None]) / std_k[None, None, :, None]).to(torch.float32)

    # Tabular features
    left_keys, right_keys, base_keys = keys
    if int(hparams["tabular_data"]) == 1 and side == "left":
        tabular_side = _stack_side_tabular(curr, left_keys, None, device)
        tabular_side = normalize_tabular(tabular_side, left_keys, dataset.tabular_stats)
    elif int(hparams["tabular_data"]) == 1 and side == "right":
        tabular_side = _stack_side_tabular(curr, None, right_keys, device)
        tabular_side = normalize_tabular(tabular_side, right_keys, dataset.tabular_stats)
    else: # int(hparams["tabular_data"]) == 2 or ==0:
        tabular_side = _stack_side_tabular(curr, left_keys, right_keys, device)
        tabular_side = normalize_tabular(tabular_side, left_keys + right_keys, dataset.tabular_stats)

    if base_keys:  # Only stack if base_keys is not empty
        tabular_base = torch.stack([curr["base_info"][k] for k in base_keys], dim=1).to(device)
        tabular_base = normalize_tabular(tabular_base, base_keys, dataset.tabular_stats)


    # Labels
    pair_info = batch["pair_info"]
    gps_out   = compute_labels_from_gps(
        pair_info[f"{side}_deltagps"], pair_info[f"{side}_deltagps_std"],
        hparams, device,
    )
    return {
        "x":            x,
        "pre_mask":     pre_mask,
        "post_mask":    post_mask,
        "labels":       gps_out["labels"],
        "mean_delta":   gps_out["mean_delta"],
        "std_delta":    gps_out["std_delta"],
        "tabular_side": tabular_side,
        "tabular_base": tabular_base,
    }


def prepare_newencoding_both_sides(batch, device, dataset, hparams, keys) -> dict:
    """
    Prepare inputs for both sides and concatenate them along the batch dimension.
    Kinematics are zero-padded to the longer sequence length.
    Also encodes delta_t with Fourier features and appends treatment info.
    """
    left  = prepare_newencoding(batch, device, dataset, hparams, keys, side="left")
    right = prepare_newencoding(batch, device, dataset, hparams, keys, side="right")

    # Pad kinematics to common length
    sl, sr  = left["x"].shape[1], right["x"].shape[1]
    max_len = max(sl, sr)
    if sl < max_len:
        left["x"]  = F.pad(left["x"],  (0, 0, 0, 0, 0, max_len - sl))
    if sr < max_len:
        right["x"] = F.pad(right["x"], (0, 0, 0, 0, 0, max_len - sr))

    delta_t_raw = batch["pair_info"]["delta_t"].to(device)
    traitement  = batch["pair_info"]["traitement"].to(device)
    
    #traitement_enc = fourier_encode_delta_t(traitement, 2, 0, 8)
    #if int(hparams["tabular_data"]) != 0:
        # Filter out None values before concatenating
    left_tensors = [left["tabular_base"], left["tabular_side"]]
    left_tensors = [t for t in left_tensors if t is not None]
    tabular_left = torch.cat(left_tensors, dim=1) if left_tensors else None
    
    right_tensors = [right["tabular_base"], right["tabular_side"]]
    right_tensors = [t for t in right_tensors if t is not None]
    tabular_right = torch.cat(right_tensors, dim=1) if right_tensors else None
    #else:
    #    tabular_left = None
    #    tabular_right = None
    # Side indices: 0 = left, 1 = right
    side_left  = torch.zeros(left["x"].shape[0], dtype=torch.long, device=device)
    side_right = torch.ones(left["x"].shape[0],  dtype=torch.long, device=device)

    def cat(key):
        return torch.cat([left[key], right[key]], dim=0)

    return {
        "x":           cat("x"),
        "pre_mask":    cat("pre_mask"),
        "post_mask":   cat("post_mask"),
        "labels":      cat("labels"),
        "mean_delta":  cat("mean_delta"),
        "std_delta":   cat("std_delta"),
        "delta_t_enc": torch.cat([delta_t_raw, delta_t_raw], dim=0),
        "nb_traitement": torch.cat([traitement, traitement], dim=0),
        "tabular":     torch.cat([tabular_left, tabular_right], dim=0) if tabular_left is not None and tabular_right is not None else None,
        "side_idx":    torch.cat([side_left, side_right], dim=0),
    }


def fourier_encode_delta_t(delta_t: torch.Tensor, K: int = 16,
                            min_t: float = 18.0, max_t: float = 36.0) -> torch.Tensor:
    """
    Encode a scalar time delta (in months) as K Fourier features
    (K/2 sines + K/2 cosines) after normalising to [0, 1].

    Args:
        delta_t: (B,) tensor of time deltas in months.
        K:       Total number of frequency features (must be even).
        min_t:   Minimum expected delta_t for normalisation.
        max_t:   Maximum expected delta_t for normalisation.

    Returns:
        Tensor of shape (B, K).
    """
    t     = (delta_t - min_t) / (max_t - min_t)
    freqs = torch.arange(1, K // 2 + 1, device=delta_t.device, dtype=torch.float32)
    angles = 2 * torch.pi * freqs * t.unsqueeze(-1)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


# ============================================================
# FORWARD PASS
# ============================================================
def count_to_valid_mask(counts, N, device) -> torch.Tensor:
    """Convert a tensor of sequence lengths to a boolean valid-position mask of shape (B, N)."""
    return torch.arange(N, device=device).unsqueeze(0) < counts.long().unsqueeze(1)


def _class_ids_from_delta(delta, hparams):
    delta = torch.round(delta, decimals=3)
    low, high = float(hparams["low"]), float(hparams["high"])
    if hparams["num_classes"] == 2:
        return (delta >= low).long()
    return torch.where(delta > high, 2, torch.where(delta >= low, 1, 0))


def _mean_gps_from_normalized_kinematics(
    x, pre_mask, side_idx, kin_stats, features
):
    from utils.gps_utils import compute_gps, LEFT_REF, RIGHT_REF

    if features is None:
        raise ValueError("GPS-preserving augmentation requires the dataset kinematic features.")

    refs = {"left": LEFT_REF.T, "right": RIGHT_REF.T}
    gps_by_sample = x.new_zeros(x.shape[0])
    has_cycles = pre_mask > 0
    for side_id, side in enumerate(("left", "right")):
        selected = side_idx == side_id
        if not selected.any():
            continue
        stats = kin_stats.get(side)
        if not stats:
            raise ValueError(f"GPS-preserving augmentation requires {side} kinematic statistics.")

        mean = stats["mean"].to(device=x.device, dtype=x.dtype)
        std = stats["std"].to(device=x.device, dtype=x.dtype)
        raw_x = x[selected] * std[None, None, :, None] + mean[None, None, :, None]
        x_ref = torch.as_tensor(
            refs[side][features], device=x.device, dtype=x.dtype
        )
        cycle_gps = compute_gps(raw_x, x_ref)
        valid_cycles = count_to_valid_mask(
            pre_mask[selected], x.shape[1], x.device
        ).to(cycle_gps.dtype)
        mean_gps = (cycle_gps * valid_cycles).sum(dim=1) / valid_cycles.sum(
            dim=1
        ).clamp_min(1)
        gps_by_sample[selected] = mean_gps

    return gps_by_sample, has_cycles


def compute_feats(
    x, models, hparams, augment, pre_mask, tabular, delta_t_enc, side_idx,
    nb_traitement, mean_delta=None, kin_stats=None, features=None,
) -> dict:
    """
    Apply data augmentation (optional), encode kinematics, and condition
    representations with FiLM modules for delta_t and side.
    Also encodes the tabular vector and optionally applies side conditioning to it.
    Training augmentations are rejected per sample if their GPS shift changes
    the class implied by the pair's delta-GPS target.

    Returns:
        dict with keys 'kinematics' (B, N, d_model) and 'tab_vec' (B, d_model) or None.
    """
    B, N, _, _ = x.shape
    feature_encoder     = models.get("encoder")
    tab_encoder         = models.get("tab_encoder")
    film_module = models.get("film_condition")
    tabular_film_module = models.get("tabular_film_module")
    feature_mode = resolve_feature_mode(hparams)

    if augment and feature_mode != "tabular_only":
        if mean_delta is None or kin_stats is None:
            raise ValueError(
                "Augmentation requires mean_delta and fold-specific kinematic "
                "statistics to preserve the target class."
            )
        original_gps, has_cycles = _mean_gps_from_normalized_kinematics(
            x, pre_mask, side_idx, kin_stats, features
        )
        for i, aug in hparams["augmentations"].items():
            if i in hparams["to_apply"]:
                candidate = aug(x.clone())
                candidate_gps, _ = _mean_gps_from_normalized_kinematics(
                    candidate, pre_mask, side_idx, kin_stats, features
                )
                adjusted_delta = mean_delta - (candidate_gps - original_gps)
                preserves_class = (
                    _class_ids_from_delta(adjusted_delta, hparams)
                    == _class_ids_from_delta(mean_delta, hparams)
                )
                accept = (preserves_class & has_cycles).view(B, 1, 1, 1)
                x = torch.where(accept, candidate, x)

    if feature_mode == "tabular_only":
        # A fixed placeholder prevents sequence length and cycle count from leaking.
        kinematics = x.new_zeros((B, 1, hparams["hidden_dim"]))
    else:
        valid_mask = count_to_valid_mask(pre_mask, N, x.device)
        kinematics = feature_encoder.encode(x, ~valid_mask)
        if hparams["condition"]:
            kinematics = film_module(kinematics, delta_t_enc, nb_traitement, side_idx)

    if feature_mode != "kinematics_only" and int(hparams["tabular_data"]) != 0:
        tab_vec, missing = tab_encoder(tabular)
        if hparams["condition"]:
            tab_vec = tabular_film_module(tab_vec, delta_t_enc, nb_traitement, side_idx)
    else:
        if hparams["naive_concat"]:
            tab_vec = tabular
        else:
            tab_vec = None
        missing = None
    return {"kinematics": kinematics, "tab_vec": (tab_vec,missing)}


def compute_forward(kinematics, tab_vec, pre_mask, models, hparams, phase=None, ignore_tabular=False, **kwargs) -> dict:
    """
    Run the classification and regression heads on encoded kinematics.
    When the classification loss weight is zero, synthesises soft class
    probabilities from the regression mean via a sigmoid mapping.

    Returns:
        dict with keys 'cls' (B, num_classes) and 'reg' {'mu', 'log_sigma'}.
    """
    kwargs["naive_concat"] = hparams.get("naive_concat", False)
    feature_mode = resolve_feature_mode(hparams)
    ignore_tabular = (
        ignore_tabular
        or feature_mode == "kinematics_only"
    )
    if feature_mode == "tabular_only":
        valid_mask = torch.ones(
            (kinematics.shape[0], 1), dtype=torch.bool, device=kinematics.device
        )
    else:
        valid_mask = count_to_valid_mask(pre_mask, kinematics.shape[1], kinematics.device)
    results    = {}

    for key in ("cls","reg"):
        if key == "cls" and phase == "kin_only" and "kin_only_cls" in models:
            model = models["kin_only_cls"]
        else:
            model = models[key]

        sig   = inspect.signature(model.forward)
        kw    = {k: v for k, v in ({"ignore_tabular": ignore_tabular, **kwargs}).items() if k in sig.parameters}
        args  = [kinematics, valid_mask]
        if "tab_embedding" in sig.parameters:
            args.append(tab_vec[0])
        if "tab_mask" in sig.parameters:
            args.append(tab_vec[1])
        results[key] = model(*args, **kw)

    bin_pred      = results["cls"]
    mu, log_sigma = results["reg"] if results["reg"] is not None else (None, None)

    if hparams["loss_weights"]["cls"] == 0.0 and mu is not None:
        sharpness = hparams.get("sigmoid_sharpness", 2.0)
        low, high = float(hparams["low"]), float(hparams["high"])
        if hparams["num_classes"] == 2:
            #p_class1 = torch.sigmoid((mu - low) * sharpness)
            #bin_pred = torch.cat([1 - p_class1, p_class1], dim=-1)
            bin_pred = torch.where(mu < low, torch.tensor([[1.0, 0.0]], device=mu.device), torch.tensor([[0.0, 1.0]], device=mu.device))
        else:
            p_above_low  = torch.sigmoid((mu - low)  * sharpness)
            p_above_high = torch.sigmoid((mu - high) * sharpness)
            bin_pred     = torch.stack(
                [1 - p_above_low, p_above_low - p_above_high, p_above_high], dim=1
            ).squeeze()
    return {"cls": bin_pred, "reg": {"mu": mu, "log_sigma": log_sigma}}


# ============================================================
# LOSS & METRICS
# ============================================================
def compute_loss(preds, targets, criterions, mean_delta, dataset, hparams) -> dict:
    """
    Compute individual and total weighted losses for each criterion.
    Regression targets are standardised using dataset-level GPS statistics.
    SoftLoss receives the raw mean_delta instead of the standardised target.
    For binary classification with 1 logit, reshapes targets to match logits shape.

    Returns:
        dict with per-criterion losses and a 'total' key.
    """
    loss        = {}
    reg_targets = (mean_delta - dataset.mean_deltagps) / max(dataset.std_deltagps, 1e-8)
    
    # For binary classification with 1 logit, reshape targets to (B, 1) and convert to float
    cls_targets = targets
    if hparams["num_classes"] == 2 and preds["cls"].shape[-1] == 1:
        cls_targets = targets.float().unsqueeze(-1)  # (B,) -> (B, 1) and convert to float
    
    for key, loss_fn in criterions.items():
        inp = preds["reg"] if key == "reg" else preds[key]
        tgt = reg_targets  if key == "reg" else cls_targets
        if isinstance(loss_fn, SoftLoss):
            tgt = mean_delta
        loss[key] = loss_fn(inp, tgt) * hparams["loss_weights"].get(key, 1.0)
    loss["total"] = sum(loss.values())
    return loss


def compute_metrics(y_pred_cls, y_true_cls, hparams, y_true_reg=None, y_pred_reg=None, **kwargs) -> dict:
    """
    Evaluate all classification and regression metrics defined in hparams.
    Handles both logits and class predictions for y_pred_cls.
    For binary classification (num_classes=2) with 1 logit: converts logit to class prediction.
    Extra keyword arguments are forwarded to metric functions that accept them.

    Returns:
        dict mapping metric name → rounded float value.
    """
    # Convert logits to class predictions if necessary
    if not isinstance(y_pred_cls, torch.Tensor):
        y_pred_cls = torch.tensor(y_pred_cls)
    if not isinstance(y_pred_reg, torch.Tensor) and y_pred_reg is not None:
        y_pred_reg = torch.tensor(y_pred_reg)
    if not isinstance(y_true_cls, torch.Tensor):
        y_true_cls = torch.tensor(y_true_cls)
    if not isinstance(y_true_reg, torch.Tensor) and y_true_reg is not None:
        y_true_reg = torch.tensor(y_true_reg)
    if y_pred_cls.dim() > 1:
        if hparams["num_classes"] == 2 and y_pred_cls.shape[-1] == 1:
            # Binary classification: 1 logit -> convert to class prediction
            if hparams["soft_labels"]:
                y_pred_cls = torch.sigmoid(y_pred_cls.squeeze(-1))
            else:
                y_pred_cls = (y_pred_cls.squeeze(-1) > 0.0).long()
        else:
            # Multiclass: use argmax
            y_pred_cls = y_pred_cls.argmax(dim=-1)
    else:
        # Already 1D, treat as class predictions
        y_pred_cls = y_pred_cls.long()

    y_true_cls = y_true_cls.reshape(-1)
    y_pred_cls = y_pred_cls.reshape(-1)
    if y_true_cls.shape[0] != y_pred_cls.shape[0]:
        raise ValueError(
            f"Classification metric inputs have inconsistent sample counts: "
            f"y_true={tuple(y_true_cls.shape)}, y_pred={tuple(y_pred_cls.shape)}"
        )

    if y_true_reg is not None and y_pred_reg is not None:
        y_true_reg = y_true_reg.reshape(-1)
        y_pred_reg = y_pred_reg.reshape(-1)
        if y_true_reg.shape[0] != y_pred_reg.shape[0]:
            raise ValueError(
                f"Regression metric inputs have inconsistent sample counts: "
                f"y_true={tuple(y_true_reg.shape)}, y_pred={tuple(y_pred_reg.shape)}"
            )
    
    metrics = {}
    for key, metric in {**hparams["metrics_cls"], **hparams["metrics_reg"]}.items():
        sig    = inspect.signature(metric)
        kw     = {k: v for k, v in kwargs.items() if k in sig.parameters}
        is_reg = key in hparams["metrics_reg"]
        
        if is_reg and (y_true_reg is None or y_pred_reg is None):
            # Skip regression metrics if not provided
            continue
            
        metrics[key] = metric(
            y_true_reg if is_reg else y_true_cls,
            y_pred_reg if is_reg else y_pred_cls,
            **kw,
        )
        metrics[key] = np.round(metrics[key], 4)
    return metrics


class PairsDataset(torch.utils.data.Dataset):
    """
    Lightweight wrapper that exposes a specific list of pairs from a SessionDataset
    without modifying the underlying dataset's state.
    Supports augmented pairs where the 'next' kinematics are replaced with
    a pre-computed augmented version stored in the pair dict.
    """

    def __init__(self, session_dataset, pairs):
        self.base  = session_dataset
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        pair    = self.pairs[idx]
        current = self.base._get_session_by_idx(pair["idx_curr"])
        next_   = self.base._get_session_by_idx(pair["idx_next"])

        if pair.get("is_augmented"):
            for side in ["left", "right"]:
                kin_key = f"{side}_kinematics"
                aug_key = f"{side}_kin_aug"
                if aug_key in pair and kin_key in next_[side]:
                    kin_aug = torch.from_numpy(pair[aug_key]).float()
                    if self.base.features is not None:
                        kin_aug = kin_aug[:, self.base.features]
                    next_[side][kin_key] = kin_aug

        return {"pair_info": pair, "current": current, "next": next_}


def get_pair_label(p, threshold, num_classes=3):
    """
    Assign a class label to a pair based on the average GPS delta across sides.
    Returns 0 (improvement), 1 (stable), or 2 (worsening) for 3-class mode,
    or 0/1 for binary mode.
    """
    y = np.mean([p["left_deltagps"], p["right_deltagps"]])
    if num_classes == 2:
        return int(y >= threshold[0])
    return 0 if y < threshold[0] else (2 if y > threshold[1] else 1)


def build_weighted_sampler(pairs, hparams):
    """
    Create a WeightedRandomSampler that balances classes by inverse frequency.
    """
    labels = np.array([
        gps_to_label(np.mean([p["left_deltagps"], p["right_deltagps"]]), hparams)
        for p in pairs
    ], dtype=int)
    class_counts = np.bincount(labels, minlength=hparams["num_classes"])
    if np.any(class_counts == 0):
        logging.warning("One or more classes have zero examples for weighted sampling.")
    class_weights = 1.0 / (class_counts + 1e-8)
    sample_weights = torch.from_numpy(class_weights[labels]).double()
    return torch.utils.data.WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )


def gen_newdataloaders(dataset, train_ipps, val_ipps, batch_size,
                       hparams=None, use_weighted_sampler=False,
                       unlimited_train=False):
    """
    Build train and validation DataLoaders from pre-split IPP sets.

    When unlimited_train is False, training uses only pairs whose delta_t is
    between hparams["min"] and hparams["max"]. When unlimited_train is True,
    training uses every available pair regardless of delta_t.

    Validation always uses consecutive pairs.

    If use_weighted_sampler is True, the train loader uses a WeightedRandomSampler
    to compensate class imbalance instead of standard shuffle.
    """
    from dataset.SessionDataset import collate_pair_fn_full

    train_pairs = [p for p in dataset.pairs_all if p["ipp"] in train_ipps]
    if not unlimited_train and hparams is not None:
        train_pairs = [
            p for p in train_pairs
            if p["delta_t"] >= hparams["min"] and p["delta_t"] <= hparams["max"]
        ]
    val_pairs = [p for p in dataset.pairs_consecutive if p["ipp"] in val_ipps]

    sampler = None
    if use_weighted_sampler and hparams is not None:
        sampler = build_weighted_sampler(train_pairs, hparams)
        logging.info("Using WeightedRandomSampler for train loader.")

    train_kwargs = {
        "batch_size": batch_size,
        "collate_fn": collate_pair_fn_full,
    }
    if sampler is not None:
        train_kwargs["sampler"] = sampler
    else:
        train_kwargs["shuffle"] = True

    train_loader = DataLoader(PairsDataset(dataset, train_pairs), **train_kwargs)
    val_loader = DataLoader(
        PairsDataset(dataset, val_pairs),
        batch_size=batch_size, collate_fn=collate_pair_fn_full, shuffle=False,
    )
    return train_loader, val_loader


def augment_extreme_pairs(pairs, dataset, n_augmented_low=50, n_augmented_high=50):
    """
    Generate synthetic pairs by augmenting extreme GPS-delta cases in both directions
    (large improvement and large worsening). For each direction, n_augmented/2 pairs
    are produced by applying random GPS-aware augmentation to kinematics and
    recomputing the delta GPS accordingly. Pairs that fail to meet the threshold
    after augmentation are discarded.
    """
    from utils.gps_utils import compute_gps, LEFT_REF, RIGHT_REF
    from utils.data_augmentation import apply_random_augmentation_gps_aware
    thr_low, thr_high = -6.6, 5.6
    extreme_high = [p for p in pairs if max(p["left_deltagps"], p["right_deltagps"]) >  thr_high]
    extreme_low  = [p for p in pairs if min(p["left_deltagps"], p["right_deltagps"]) < thr_low]

    logging.info(
        f"Cas extrêmes : {len(extreme_high)} aggravations, "
        f"{len(extreme_low)} améliorations extrêmes"
    )

    if len(extreme_high) < 2 and len(extreme_low) < 2:
        logging.warning("Pas assez de cas extrêmes dans les deux directions")
        return []

    x_ref          = {"left": LEFT_REF.T, "right": RIGHT_REF.T}
    augmented      = []
    tasks = [
        (extreme_high, "above", thr_high),
        (extreme_low,  "below", thr_low),
    ]

    for extreme_pool, direction, threshold in tasks:
        if len(extreme_pool) < 2:
            logging.warning(f"Pas assez de cas pour direction={direction}, skip")
            continue
        if direction == "above":
            #n = min(n_augmented_high, len(extreme_pool) * 2)
            n = n_augmented_high
        else:            
            n = min(n_augmented_low, len(extreme_pool) * 2)
        logging.info(f"Augmentation pour '{direction}' : {n} paires synthétiques ({len(extreme_pool)} cas extrêmes disponibles)")
        for i in range(n):
            p     = extreme_pool[np.random.randint(len(extreme_pool))]
            new_p = dict(p)
            new_p["is_augmented"] = True

            for side in ["left", "right"]:
                other_side  = "right" if side == "left" else "left"
                side_delta  = p[f"{side}_deltagps"]
                x_ref_feat  = x_ref[side][dataset.features]

                # Determine source side for augmentation
                if direction == "above" and side_delta > threshold:
                    source_side = side
                elif direction == "below" and side_delta < threshold:
                    source_side = side
                elif direction == "above" and p[f"{other_side}_deltagps"] > threshold:
                    source_side = other_side
                elif direction == "below" and p[f"{other_side}_deltagps"] < threshold:
                    source_side = other_side
                else:
                    new_p[f"{side}_deltagps"] = p[f"{side}_deltagps"]
                    new_p[f"{side}_kin_aug"]  = None
                    continue

                src_cnt_key = f"{source_side}_kinematics_count"
                src_kin_key = f"{source_side}_kinematics"

                idx   = p["idx_next"]
                count = int(dataset.data[src_cnt_key][idx])
                start = int(dataset._start_indices[src_cnt_key][idx])
                kin   = dataset.data[src_kin_key][start:start + count].cpu().numpy()

                if count == 0:
                    new_p[f"{side}_kin_aug"] = None
                    continue

                idx_curr   = p["idx_curr"]
                count_curr = int(dataset.data[src_cnt_key][idx_curr])
                start_curr = int(dataset._start_indices[src_cnt_key][idx_curr])
                kin_curr   = dataset.data[src_kin_key][start_curr:start_curr + count_curr]
                old_gps_mean = float(np.mean(np.asarray(
                    compute_gps(kin_curr[:, dataset.features], x_ref_feat)
                )))

                kin_aug, new_gps_mean = apply_random_augmentation_gps_aware(
                    kin,
                    features        = dataset.features,
                    x_ref_feat      = x_ref_feat,
                    old_gps_mean    = old_gps_mean,
                    delta_threshold = threshold,
                    direction       = direction,
                    n_augments      = 4,
                )

                new_p[f"{side}_deltagps"] = new_gps_mean - old_gps_mean
                new_p[f"{side}_kin_aug"]  = kin_aug

            # Keep pair only if it still satisfies the threshold after augmentation
            left_d, right_d = new_p["left_deltagps"], new_p["right_deltagps"]
            valid = (
                max(left_d, right_d) > threshold if direction == "above"
                else min(left_d, right_d) < threshold
            )
            if valid:
                augmented.append(new_p)
            else:
                logging.debug(
                    f"Paire rejetée ({direction}) : left={left_d:.2f} right={right_d:.2f}"
                )
    return augmented


# ============================================================
# VALIDATION
# ============================================================
def _accumulate(existing, new):
    """Concatenate a new array to an existing one, initialising if None."""
    if isinstance(new, dict):
        if existing is None:
            return new
        for k, v in new.items(): 
            value = v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v
            key_value = existing.get(k).detach().cpu().numpy() if isinstance(existing.get(k), torch.Tensor) else existing.get(k)
            existing[k] = _accumulate(key_value, value)
        return existing
    if existing is None:
        return new
    if new is None:
        return existing

    existing = np.asarray(existing)
    new = np.asarray(new)
    if existing.ndim != new.ndim:
        raise ValueError(
            f"Cannot accumulate arrays with different ranks: "
            f"{existing.shape} and {new.shape}"
        )

    if existing.shape[1:] != new.shape[1:]:
        target_shape = tuple(max(old, current) for old, current in zip(existing.shape[1:], new.shape[1:]))

        def pad_to_target(array):
            padding = [(0, 0)] + [
                (0, target - current)
                for current, target in zip(array.shape[1:], target_shape)
            ]
            return np.pad(array, padding, mode="constant", constant_values=0)

        existing = pad_to_target(existing)
        new = pad_to_target(new)

    return np.concatenate((existing, new), axis=0)


def compute_val(models, val_loader, device, dataset, hparams, keys, best_epoch, return_gate=False, save_path=None) -> dict:
    """
    Run a full validation pass over val_loader without gradient computation.
    Accumulates predictions, labels, GPS deltas, and confusion matrices.

    Returns:
        dict with arrays for labels, predictions, regressed values, confusion
        matrices, and rows for CSV export.
    """
    dataset.set_mode("val")
    all_labels = all_preds = all_preds_full = None
    all_delta  = all_delta_std = all_regressed = all_regressed_std = None
    all_gps_before = None
    matrices = None
    csv_rows, csv_base_keys = [], None
    labels_list = [0, 1] if hparams["num_classes"] == 2 else [0, 1, 2]
    all_gate_info = None
    row_feature_indices = []
    with torch.no_grad():
        for batch in val_loader:
            inputs = prepare_newencoding_both_sides(batch, device, dataset, hparams, keys)
            
            feats  = compute_feats(
                inputs["x"], models,
                hparams, augment=False, pre_mask=inputs["pre_mask"],
                tabular=inputs["tabular"], delta_t_enc=inputs["delta_t_enc"],
                side_idx=inputs["side_idx"], nb_traitement=inputs["nb_traitement"]
            )
            if return_gate and models["cls"]:
                predictions = compute_forward(
                    feats["kinematics"], feats["tab_vec"],
                    pre_mask=inputs["pre_mask"], models=models,
                    epoch=best_epoch, hparams=hparams, return_gate=return_gate
                )
                gate_info = predictions["cls"][1]
                predictions["cls"] = predictions["cls"][0]
                all_gate_info = _accumulate(all_gate_info, gate_info)
            else:
                predictions = compute_forward(
                    feats["kinematics"], feats["tab_vec"],
                    pre_mask=inputs["pre_mask"], models=models,
                    epoch=best_epoch, hparams=hparams
                )
            targets         = inputs["labels"].detach().cpu().numpy()
            pred_full_batch = predictions["cls"].detach().cpu().numpy()
            
            # Handle binary classification (1 logit) vs multiclass (num_classes logits)
            if hparams["num_classes"] == 2:
                # Binary: predictions["cls"] shape is (B, 1)
                pred_cls_batch  = (predictions["cls"].squeeze(-1) > 0.0).long().detach().cpu().numpy().reshape(-1)
                pred_probs      = torch.sigmoid(predictions["cls"].squeeze(-1)).detach().cpu().numpy().reshape(-1)  # (B,)
                confidence_batch = np.maximum(pred_probs, 1 - pred_probs)  # confidence = max(p, 1-p)
            else:
                # Multiclass: predictions["cls"] shape is (B, num_classes)
                pred_cls_batch  = predictions["cls"].argmax(dim=-1).detach().cpu().numpy()
                pred_probs      = F.softmax(predictions["cls"], dim=-1).detach().cpu().numpy()
                confidence_batch = np.max(pred_probs, axis=-1)
            pred_cls_batch = np.asarray(pred_cls_batch).reshape(-1)
            confidence_batch = np.asarray(confidence_batch).reshape(-1)
            targets = np.asarray(targets).reshape(-1)
            pred_full_batch = np.asarray(pred_full_batch)
            if pred_full_batch.ndim == 0:
                pred_full_batch = pred_full_batch.reshape(1)
            y_reg           = (
                predictions["reg"]["mu"] * dataset.std_deltagps + dataset.mean_deltagps
            ).detach().cpu().numpy()
            #y_reg_std = predictions["reg"]["log_sigma"].detach().cpu().numpy()

            if hparams["soft_labels"]:
                soft_targets = inputs["labels"].detach().cpu().numpy()
                mat = soft_confusion_matrix(soft_targets, pred_probs)
            else:
                mat       = confusion_matrix(targets, pred_cls_batch, labels=labels_list)
            matrices       = mat       if matrices       is None else matrices       + mat

            mgb_l = np.array([g.mean().item() for g in batch["current"]["left"]["left_gps"]])
            mgb_r = np.array([g.mean().item() for g in batch["current"]["right"]["right_gps"]])
            mga_l = np.array([g.mean().item() for g in batch["next"]["left"]["left_gps"]])
            mga_r = np.array([g.mean().item() for g in batch["next"]["right"]["right_gps"]])

            all_labels        = _accumulate(all_labels,        targets)
            all_preds         = _accumulate(all_preds,         pred_cls_batch)
            all_preds_full    = _accumulate(all_preds_full,    pred_full_batch)
            all_delta         = _accumulate(all_delta,         inputs["mean_delta"].detach().cpu().numpy())
            all_delta_std     = _accumulate(all_delta_std,     inputs["std_delta"].detach().cpu().numpy())
            all_regressed     = _accumulate(all_regressed,     y_reg)
            #all_regressed_std = _accumulate(all_regressed_std, y_reg_std)
            all_gps_before    = _accumulate(all_gps_before,    np.concatenate([mgb_l, mgb_r]))
            tabular_left = tabular_right = None
            if inputs["tabular"] is not None:
                B = inputs["tabular"].shape[0] // 2
                tabular_left  = inputs["tabular"][:B]
                tabular_right = inputs["tabular"][B:]
                row_feature_indices.extend([(i, "left") for i in range(B)] + [(B + i, "right") for i in range(B)])
            csv_rows, csv_base_keys = make_csv(
                csv_rows, csv_base_keys, batch,
                mgb_l, mgb_r, mga_l, mga_r,
                y_reg, pred_cls_batch, confidence_batch, targets,
                tabular_left, tabular_right,
            )
        if return_gate:
            summarized_gate = summarize_gate(all_gate_info)
            #plot_gate_distribution(summarized_gate["relative_tab_weight"], save_path=save_path)
            #plot_gate_per_dim_heatmap(summarized_gate["gate_per_dim"], save_path=save_path)
    return {
        "labels":        all_labels,
        "preds":         all_preds,
        "preds_full":    all_preds_full,
        "regressed":     all_regressed,
        #"regressed_std": all_regressed_std,
        "delta":         all_delta,
        "delta_std":     all_delta_std,
        "matrices":      matrices,
        "gps_before":    all_gps_before,
        "csv_rows":      csv_rows,
        "csv_base_keys": csv_base_keys,
        "row_feature_indices": row_feature_indices,
    }

def soft_confusion_matrix(y_true_soft, y_pred_prob):
    """
    y_true_soft: (N,) probabilité classe 1
    y_pred_prob: (N,) probabilité prédite classe 1
    """

    cm = np.zeros((2, 2))

    for t, p in zip(y_true_soft, y_pred_prob):
        cm[1, 1] += t * p
        cm[1, 0] += t * (1 - p)
        cm[0, 1] += (1 - t) * p
        cm[0, 0] += (1 - t) * (1 - p)

    return cm

def summarize_gate(gate_info):
    gate = torch.tensor(gate_info["gate"])                  # (B, d_model)
    cycles = torch.tensor(gate_info["cycles_pooled"])
    tab = torch.tensor(gate_info["tab_proj"])

    # (a) Scalaire par échantillon : gate moyen sur les features
    gate_scalar = gate.mean(dim=-1)            # (B,)

    # (b) Contribution relative en norme (plus interprétable cliniquement)
    # "combien pèse le terme tabulaire vs kinématique dans le vecteur final"
    tab_contrib_norm = (gate * tab).norm(dim=-1)      # (B,)
    cycles_norm = cycles.norm(dim=-1)                  # (B,)
    #tab_contrib_norm = tab.norm(dim=-1)      # (B,)
    #cycles_norm = (gate * cycles).norm(dim=-1)                  # (B,)
    relative_tab_weight = tab_contrib_norm / (tab_contrib_norm + cycles_norm + 1e-8)  # (B,) ∈ [0,1]

    return {
        "gate_scalar": gate_scalar,
        "relative_tab_weight": relative_tab_weight,
        "gate_per_dim": gate,  # pour le heatmap par feature
    }

import matplotlib.pyplot as plt

def plot_gate_distribution(relative_tab_weight, save_path=None):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(relative_tab_weight.cpu().numpy(), bins=35, color="steelblue", edgecolor="k", alpha=0.8)
    ax.set_xlabel("Poids relatif de tab_proj (0 = full cinématique, 1 = full tabulaire)")
    ax.set_ylabel("Nombre d'échantillons")
    ax.set_title("Distribution de la contribution tabulaire dans la fusion")
    if save_path is not None:
        print("Saving gate distribution plot to:", os.path.join(save_path, "gate_distribution.jpg"))
        plt.savefig(os.path.join(save_path, "gate_distribution.jpg"))
    plt.close()

def plot_gate_per_dim_heatmap(gate_per_dim, n_samples=50, save_path=None):
    # gate_per_dim: (B, d_model), on prend un sous-échantillon pour lisibilité
    subset = gate_per_dim[:n_samples].cpu().numpy()
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(subset, aspect="auto", cmap="RdBu_r", vmin=0, vmax=1)
    ax.set_xlabel("Dimension du fusion space (d_model)")
    ax.set_ylabel("Échantillon")
    ax.set_title("Gate par dimension et par échantillon")
    plt.colorbar(im, ax=ax, label="valeur du gate (σ)")
    if save_path is not None:
        plt.savefig(os.path.join(save_path, "gate_per_dim_heatmap.jpg"))
    plt.close()
# ============================================================
# PLOTTING
# ===========================================================
import example
def plot_metrics(models, val_loader, device, dataset, hparams, keys, best_epoch, save_path) -> dict:
    """
    Orchestrate the full evaluation pipeline:
      1. Run compute_val to gather all predictions.
      2. Plot ROC curves and derive Youden-optimal threshold (binary) or argmax (multiclass).
      3. Save confusion matrices, predictions CSV, and session summary.
      4. Compute and return a metrics dict (base argmax + threshold-adjusted).
    """
    num_classes  = hparams["num_classes"]
    target_names = (
        ["Amélioration", "Aggravation"] if num_classes == 2
        else ["Amélioration", "Stabilisation", "Aggravation"]
    )
    return_gate = True if isinstance(models["cls"], example.models.cls_head.GatedFusion) else False
    val_out      = compute_val(models, val_loader, device, dataset, hparams, keys, best_epoch, 
                               return_gate=return_gate, save_path=save_path)
    all_labels   = val_out["labels"]
    ordinal_pred = torch.from_numpy(val_out["preds_full"])

    roc_thresholds = compute_rocCurve(
        ordinal_pred, all_labels,
        val_out["delta"], val_out["delta_std"],
        num_classes, target_names,
        val_out["regressed"], hparams,
        os.path.join(save_path, "val_rmse"), save_path, val_out["gps_before"],
    )

    if num_classes == 2:
        all_preds = (ordinal_pred > 0.0).long().numpy().flatten()
        # Binary classification: ordinal_pred shape is (B, 1)
        probs = torch.sigmoid(ordinal_pred).numpy()
        youden_thr = float(roc_thresholds)
        all_preds_adjusted = (probs.flatten() >= youden_thr).astype(int)
        logging.info(f"Best Threshold : {youden_thr:.3f}")
    else:
        # Multiclass
        probs     = F.softmax(ordinal_pred, dim=-1).numpy()
        all_preds = ordinal_pred.argmax(dim=-1).numpy()
        all_preds_adjusted = all_preds

    logging.info(val_out["matrices"])

    if hparams["soft_labels"]:
        confusion_mat = soft_confusion_matrix(all_labels, probs)
    else:
        confusion_mat = confusion_matrix(
            all_labels, all_preds_adjusted,
            labels=list(range(hparams["num_classes"])),
        )
    logging.info("Adjusted matrix")
    logging.info(confusion_mat)

    save_conf_matrix(val_out["matrices"], save_path, hparams)
    #save_conf_matrix(confusion_mat, save_path, hparams, adjusted=True)
    seed = hparams["seed"]
    save_csv(val_out["csv_rows"], val_out["csv_base_keys"], save_path, seed=seed)

    if hparams.get("compute_tabular_importance", False) and int(hparams["tabular_data"]) != 0:
        try:
            df_eval = pd.DataFrame(val_out["csv_rows"])
            if not df_eval.empty:
                df_eval["is_correct"] = (df_eval["Predicted label"] == df_eval["True label"]).astype(int)
                df_eval["difficulty"] = (1 - df_eval["is_correct"]).astype(float)
                df_eval = df_eval.sort_values(["difficulty", "Confidence"], ascending=[False, True]).reset_index(drop=True)
                subset_size = min(int(hparams.get("worst_xai_subset", 20)), len(df_eval))
                subset_df = df_eval.head(subset_size)
                if not subset_df.empty:
                    subset_path = os.path.join(save_path, "worst_xai_subset.csv")
                    subset_df.to_csv(subset_path, index=False)
                    logging.info(f"Saved {len(subset_df)} worst-case rows for xAI to {subset_path}")
        except Exception as exc:
            logging.warning(f"Could not create worst-case xAI subset summary: {exc}")
    make_session_summary_csv(
        val_out["csv_rows"],
        output_path=os.path.join(save_path, f"session_summary_{seed}.csv"),
    )
    analyze_confidence_correlation(val_out["csv_rows"], save_path, hparams)

    if all_labels is not None and all_preds is not None and not hparams["soft_labels"]:
        logging.info(classification_report(all_labels, all_preds,
                                           target_names=target_names, zero_division=0))

    metrics      = compute_metrics(
        all_preds_adjusted, all_labels, hparams,
        torch.from_numpy(val_out["delta"]),
        torch.from_numpy(val_out["regressed"]),
        epoch=best_epoch,
    )
    metrics_base = compute_metrics(
        all_preds, all_labels, hparams,
        torch.from_numpy(val_out["delta"]),
        torch.from_numpy(val_out["regressed"]),
        epoch=best_epoch,
    )

    auc_value    = 0.0
    auc_per_class = None
    try:
        if ordinal_pred.shape[-1] == 1:
            auc_w  = BinaryAUROC()
        else:
            auc_w   = MulticlassAUROC(num_classes=ordinal_pred.shape[-1], average="weighted")
            auc_all = MulticlassAUROC(num_classes=ordinal_pred.shape[-1], average="none")
            auc_per_class = auc_all(ordinal_pred, torch.tensor(all_labels)).numpy()
        auc_value     = auc_w(ordinal_pred, torch.tensor(all_labels))
        if num_classes > 2:
            logging.info(f"Validation AUC per class : {np.round(auc_per_class, decimals=4)}")
    except Exception as e:
        logging.warning(f"AUC computation failed: {e}")

    return {
        "metrics_base": metrics_base,
        "metrics_adj":  metrics,
        "auc":          auc_value,
        "per_class":    auc_per_class,
        "matrices":     val_out["matrices"],
        "rmse":         metrics["rmse"],
        "val_out":      val_out,
    }


def same_zone(delta, regressed, hparams):
    """Return True if the true and predicted GPS deltas fall in the same class zone."""
    low, high = float(hparams["low"]), float(hparams["high"])

    def get_zone(value):
        if value < low:
            return 0
        if hparams["num_classes"] == 3:
            return 1 if value <= high else 2
        return 1

    return get_zone(delta) == get_zone(regressed)


def same_side(delta, regressed):
    """Return a boolean mask: True where delta and regressed share the same sign."""
    same_signs = np.sign(delta * regressed)
    return np.where(same_signs < 0, False, True)


def compute_rocCurve(ordinal_pred, all_labels, all_delta, all_delta_std,
                     num_classes, target_names, all_regressed, hparams,
                     plot_path, roc_path, all_gps_before=None) -> dict:
    """
    Produce and save three diagnostic plots:
      1. Predicted vs. true GPS delta (sorted by true value), coloured by zone accuracy.
      2. GPS trajectories sorted by initial GPS.
      3. Per-class ROC curves.

    Returns:
        dict mapping class index → optimal probability threshold.
    """
    gps_before_orig = all_gps_before.copy() if all_gps_before is not None else None
    delta_orig      = all_delta.copy()
    regressed_orig  = all_regressed.copy()

    sorted_data = sorted(zip(all_delta, all_regressed, all_delta_std))
    all_delta, all_regressed, all_delta_std = (
        np.array(a).flatten() for a in zip(*sorted_data)
    )

    if hparams["w_reg"] != 0.0:
        logging.info(
            f"GPS vrai — mean: {np.mean(all_delta):.2f}, std: {np.std(all_delta):.2f}, "
            f"min: {np.min(all_delta):.2f}, max: {np.max(all_delta):.2f}"
        )

    # Regression figures kept commented out for later reuse:
    # plot_deltagps_preds(all_delta, all_delta_std, all_regressed, plot_path, hparams, "cls")
    # plot_deltagps_preds(all_delta, all_delta_std, all_regressed, plot_path, hparams, "reg")
    # if gps_before_orig is not None:
    #     plot_gps_preds_cls(gps_before_orig, delta_orig, regressed_orig, plot_path, hparams)
    #     plot_gps_preds_reg(gps_before_orig, delta_orig, regressed_orig, plot_path, hparams)

    _, ax  = plt.subplots()
    
    if num_classes == 2:
        # Binary classification: ordinal_pred shape is (B, 1)
        probs = torch.sigmoid(ordinal_pred).numpy().flatten()
        fpr, tpr, thr = roc_curve(all_labels.astype(int), probs)
        best_idx = (tpr - fpr).argmax()
        optimal_threshold = thr[best_idx]
        RocCurveDisplay(fpr=fpr, tpr=tpr).plot(ax=ax, name="Binary Classification")
        thresholds = optimal_threshold
    else:
        # Multiclass classification
        probs  = F.softmax(ordinal_pred, dim=1).numpy()
        thresholds = {}
        for lab in range(num_classes):
            fpr, tpr, thr = roc_curve((all_labels == lab).astype(int), probs[:, lab])
            best_idx        = (tpr - fpr).argmax()
            thresholds[lab] = thr[best_idx]
            RocCurveDisplay(fpr=fpr, tpr=tpr).plot(ax=ax, name=target_names[lab])

    ax.plot([0, 1], [0, 1], linestyle="--", color="red")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    plt.tight_layout()
    plt.savefig(os.path.join(roc_path, "ROC.jpg"))
    plt.close()

    return thresholds


def plot_deltagps_preds(all_delta, all_delta_std, all_regressed, save_path,
                         hparams, condition="cls", epoch=None):
    """
    Scatter plot of predicted vs. true GPS deltas (sorted by true value).
    Points are coloured green (correct zone or within ±1.6) / red (incorrect).
    Polynomial trend lines are overlaid for both true and predicted series.
    """
    os.makedirs(save_path, exist_ok=True)
    
    # Ensure all arrays are 1D
    all_delta = np.asarray(all_delta).flatten()
    all_delta_std = np.asarray(all_delta_std).flatten()
    all_regressed = np.asarray(all_regressed).flatten()
    
    x = np.arange(len(all_delta))
    plt.figure(figsize=(14, 5))
    #plt.errorbar(
    #    x, all_delta, yerr=all_delta_std, fmt="o", label="Vrai GPS",
    #    color="steelblue", ecolor="steelblue", alpha=0.7,
    #    capsize=4, capthick=1.5, elinewidth=1.5, zorder=2,
    #)

    if condition == "cls":
        mask_correct = [same_zone(d, r, hparams) for d, r in zip(all_delta, all_regressed)]
    else:  # "reg"
        mask_correct = np.abs(all_delta - all_regressed) <= 1.6
    if epoch is None and hparams["w_reg"] != 0.0:
        logging.info(
            f"Regression -> Classification Accuracy {condition}: "
            f"{round(np.count_nonzero(mask_correct) / len(mask_correct), 4)}"
        )
    x_arr             = np.array(x)
    all_regressed_arr = np.array(all_regressed)
    mask_arr          = np.array(mask_correct)
    plt.scatter(x, all_delta, label="Vrai GPS", 
                color="steelblue", alpha=0.7, zorder=2)
    plt.scatter(x_arr[mask_arr],  all_regressed_arr[mask_arr],
                label="GPS prédit (correct)",   color="green", alpha=0.7, zorder=3)
    plt.scatter(x_arr[~mask_arr], all_regressed_arr[~mask_arr],
                label="GPS prédit (incorrect)", color="red",   alpha=0.7, zorder=3)
    poly      = np.poly1d(np.polyfit(x, all_regressed, 3))
    poly_true = np.poly1d(np.polyfit(x, all_delta, 3))
    
    zorder = 10 if "train" in save_path else 1
    plt.plot(x, poly(x),      "k-", linewidth=2, label="Tendance GPS prédit", zorder=zorder)
    plt.plot(x, poly_true(x), "b-", linewidth=2, label="Tendance GPS vrai", zorder=zorder)
    low, high = float(hparams["low"]), float(hparams["high"])
    for y_val, alpha in [(0, 0.5), (low, 1.0), (high, 1.0)]:
        plt.axhline(y=y_val, color="r", linestyle="--", alpha=alpha)
    if epoch == "aggregated":
        plt.title("Aggregated: vrai deltaGPS vs préd")
        fname = "Preds_aggregated.jpg"
    else:
        plt.title("vrai deltaGPS vs préd")
        fname = f"Preds_{condition}_{epoch or 'last'}.jpg"
    plt.xlabel("patient")
    plt.ylabel("Valeur deltaGPS")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, fname), dpi=150)
    plt.close()


def plot_gps_preds_cls(gps_before_orig, delta_orig, regressed_orig, save_path, hparams):
    """
    Plot GPS trajectories sorted by initial GPS value.
    The true final GPS values are coloured by classification correctness.
    """
    os.makedirs(save_path, exist_ok=True)
    idx          = np.argsort(gps_before_orig.flatten())
    gps_before_s = gps_before_orig.flatten()[idx]
    xs           = np.arange(len(gps_before_s))
    delta        = delta_orig.flatten()[idx]
    regressed    = regressed_orig.flatten()[idx]

    mask_correct = np.array([
        same_zone(d, r, hparams) for d, r in zip(delta, regressed)
    ])

    plt.figure(figsize=(12, 6))
    plt.plot(xs, gps_before_s, label="GPS initial", alpha=0.7, linewidth=2)
    plt.scatter(xs[mask_correct],  gps_before_s[mask_correct] + delta[mask_correct],
                label="GPS final (correct classification)", color="green", alpha=0.7)
    plt.scatter(xs[~mask_correct], gps_before_s[~mask_correct] + delta[~mask_correct],
                label="GPS final (incorrect classification)", color="red", alpha=0.7)

    plt.title("GPS initial et GPS final vrai (coloré selon classification)")
    plt.xlabel("Patients (triés par GPS initial)")
    plt.ylabel("Valeur GPS")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "Preds_sorted_by_gps_before_cls.jpg"), dpi=150)
    plt.close()

def plot_gps_preds_reg(gps_before_orig, delta_orig, regressed_orig, save_path, hparams):
    """
    Plot GPS trajectories (initial → true final and initial → predicted final)
    sorted by initial GPS value, with correct-sign predictions in green.
    """
    os.makedirs(save_path, exist_ok=True)
    idx          = np.argsort(gps_before_orig.flatten())
    gps_before_s = gps_before_orig.flatten()[idx]
    xs           = np.arange(len(gps_before_s))
    delta        = delta_orig.flatten()[idx]
    regressed    = regressed_orig.flatten()[idx]
    mask_correct = same_side(delta, regressed)

    plt.figure(figsize=(12, 6))
    plt.plot(xs, gps_before_s, label="GPS initial", alpha=0.7, linewidth=2)
    plt.scatter(xs, gps_before_s + delta,
                label="GPS final (vrai)", alpha=0.7)
    plt.scatter(xs[mask_correct],  (gps_before_s + regressed)[mask_correct],
                label="GPS prédit (signe correct)",   color="green", alpha=0.7)
    plt.scatter(xs[~mask_correct], (gps_before_s + regressed)[~mask_correct],
                label="GPS prédit (signe incorrect)", color="red",   alpha=0.7)

    bin_acc = round(np.count_nonzero(mask_correct) / len(mask_correct), 4)
    plt.title(f"GPS réelle vs prédit. Bin_Acc={bin_acc}")
    plt.xlabel("Patients (triés par GPS initial)")
    plt.ylabel("Valeur GPS")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "Preds_sorted_by_gps_before_reg.jpg"), dpi=150)
    plt.close()

def plot_mean_delta_distribution(train_pairs, val_pairs, save_path, fold, hparams):
    """
    Plot training and validation delta distributions separately for left and right sides.
    """
    def _extract_side_delta(pairs, side):
        key = f"{side}_deltagps"
        return np.array([float(p[key]) for p in pairs])

    train_left = _extract_side_delta(train_pairs, "left")
    train_right = _extract_side_delta(train_pairs, "right")
    val_left = _extract_side_delta(val_pairs, "left")
    val_right = _extract_side_delta(val_pairs, "right")

    if train_left.size == 0 or train_right.size == 0 or val_left.size == 0 or val_right.size == 0:
        logging.warning(f"Fold {fold}: empty train/validation delta distribution for one side")

    def _compute_bins(arrays):
        values = np.concatenate([a for a in arrays if a.size > 0])
        if values.size == 0:
            return 30
        return np.linspace(np.min(values), np.max(values), 30)

    bins = _compute_bins([train_left, train_right, val_left, val_right])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    axes[0].hist(train_left, bins=bins, color="steelblue", alpha=0.6, label="Train left")
    axes[0].hist(val_left, bins=bins, color="darkorange", alpha=0.6, label="Val left")
    axes[0].set_title("Left mean_delta distribution")
    axes[0].set_xlabel("deltaGPS")
    axes[0].set_ylabel("Count")
    axes[0].grid(alpha=0.2)
    axes[0].legend()

    axes[1].hist(train_right, bins=bins, color="steelblue", alpha=0.6, label="Train right")
    axes[1].hist(val_right, bins=bins, color="darkorange", alpha=0.6, label="Val right")
    axes[1].set_title("Right mean_delta distribution")
    axes[1].set_xlabel("deltaGPS")
    axes[1].grid(alpha=0.2)
    axes[1].legend()

    low, high = float(hparams["low"]), float(hparams["high"])
    for ax in axes:
        ax.axvline(low, color="black", linestyle="--", alpha=0.7)
        if hparams["num_classes"] == 3:
            ax.axvline(high, color="black", linestyle="--", alpha=0.7)

    fig.suptitle(f"Fold {fold} deltaGPS distribution: train vs val (left/right)")
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(os.path.join(save_path, f"delta_distribution_fold_{fold}_{hparams['augmented_pairs']}.jpg"), dpi=150)
    plt.close(fig)


# ============================================================
# CONFIDENCE ANALYSIS
# ============================================================
def analyze_confidence_correlation(csv_rows: list, save_path: str, hparams: dict) -> None:
    """
    Analyze correlation between confidence levels and prediction accuracy.
    Also analyzes confidence vs. distance to class threshold.
    Creates:
      1. Per-prediction rows with correctness and confidence binning
      2. Per-bin aggregated statistics (accuracy, mean deltaGPS error)
      3. Visualization plots including distance-to-threshold analysis
    """
    df = pd.DataFrame(csv_rows)
    
    # Add correctness column (1 if prediction matches true label, 0 otherwise)
    df["is_correct"] = (df["Predicted label"] == df["True label"]).astype(int)
    
    # Calculate distance to nearest class threshold (absolute distance)
    threshold_low = float(hparams["low"])
    if hparams["num_classes"] == 2:
        df["distance_to_threshold"] = np.abs(df["deltaGPS_true"] - threshold_low)
    else:
        threshold_high = float(hparams["high"])
        dp = df["deltaGPS_true"]
        df["distance_to_threshold"] = np.where(
            dp < threshold_low,
            threshold_low - dp,
            np.where(
                dp > threshold_high,
                dp - threshold_high,
                np.minimum(dp - threshold_low, threshold_high - dp),
            ),
        )
    
    confidence_bins = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    num_confidence_bins = len(confidence_bins) - 1
    df["confidence_bin"] = pd.cut(
        df["Confidence"], confidence_bins,
        labels=np.arange(num_confidence_bins), include_lowest=True,
        right=True,
    )
    
    bin_stats = df.groupby("confidence_bin", observed=False).agg(
        min_confidence=("Confidence", "min"),
        max_confidence=("Confidence", "max"),
        mean_confidence=("Confidence", "mean"),
        num_predictions=("Confidence", "count"),
        num_correct=("is_correct", "sum"),
        accuracy=("is_correct", "mean"),
    ).round(4)
    
    bin_stats = bin_stats.reindex(np.arange(num_confidence_bins))
    bin_stats["num_predictions"] = bin_stats["num_predictions"].fillna(0).astype(int)
    bin_stats["num_correct"] = bin_stats["num_correct"].fillna(0).astype(int)
    bin_stats["accuracy"] = bin_stats["accuracy"].fillna(0)
    bin_stats["accuracy_pct"] = (bin_stats["accuracy"] * 100).round(1)
    
    bin_stats_path = os.path.join(save_path, "confidence_bin_statistics.csv")
    bin_stats.to_csv(bin_stats_path)
    logging.info(f"Confidence bin statistics saved to {bin_stats_path}")
    
    df["distance_bin"] = pd.cut(df["distance_to_threshold"], bins=10, labels=False, include_lowest=True)
    distance_stats = df.groupby("distance_bin", observed=True).agg(
        min_distance=("distance_to_threshold", "min"),
        max_distance=("distance_to_threshold", "max"),
        mean_distance=("distance_to_threshold", "mean"),
        num_predictions=("Confidence", "count"),
        mean_confidence=("Confidence", "mean"),
        std_confidence=("Confidence", "std"),
        min_confidence=("Confidence", "min"),
        max_confidence=("Confidence", "max"),
        accuracy=("is_correct", "mean"),
    ).round(4)
    
    distance_stats["accuracy_pct"] = (distance_stats["accuracy"] * 100).round(1)
    
    distance_stats_path = os.path.join(save_path, "distance_to_threshold_statistics.csv")
    distance_stats.to_csv(distance_stats_path)
    logging.info(f"Distance-to-threshold statistics saved to {distance_stats_path}")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    ax = axes[0, 0]
    ax.plot(bin_stats["mean_confidence"], bin_stats["accuracy_pct"], 'o-', linewidth=2, markersize=8, color="steelblue")
    ax.fill_between(bin_stats["mean_confidence"], 0, bin_stats["accuracy_pct"], alpha=0.3, color="steelblue")
    ax.set_xlabel("Mean Confidence per Bin")
    ax.set_ylabel("Classification Accuracy (%)")
    ax.set_title("Confidence vs Classification Accuracy")
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 105)
    
    ax = axes[0, 1]
    confidence_bin_centers = (confidence_bins[:-1] + confidence_bins[1:]) / 2
    ax.bar(confidence_bin_centers, bin_stats["num_predictions"], width=0.09, color="green", alpha=0.6)
    ax.set_xlabel("Mean Confidence per Bin")
    ax.set_ylabel("Number of Predictions")
    ax.set_title("Distribution of Predictions Across Confidence Bins")
    ax.grid(alpha=0.3, axis="y")
    
    ax = axes[1, 0]
    scatter = ax.scatter(df["distance_to_threshold"], df["Confidence"], 
                         c=df["is_correct"], cmap="RdYlGn", s=30, alpha=0.5, edgecolors='k', linewidth=0.5)
    if len(df) > 10:
        sorted_idx = np.argsort(df["distance_to_threshold"])
        x_sorted = df["distance_to_threshold"].iloc[sorted_idx].values
        y_sorted = df["Confidence"].iloc[sorted_idx].values
        z = np.polyfit(x_sorted, y_sorted, 3)
        p = np.poly1d(z)
        x_smooth = np.linspace(x_sorted.min(), x_sorted.max(), 200)
        y_smooth = p(x_smooth)
        ax.plot(x_smooth, y_smooth, 'b-', linewidth=2.5, label='Trend', zorder=10)
    ax.set_xlabel(f"Distance to Threshold ({threshold_low:.2f})")
    ax.set_ylabel("Confidence")
    ax.set_title("Confidence vs Distance to Class Threshold (Continuous)")
    ax.grid(alpha=0.3)
    ax.legend(loc="best")
    
    ax = axes[1, 1]
    ax.plot(distance_stats["mean_distance"], distance_stats["accuracy_pct"], 'D-', linewidth=2, markersize=8, color="darkviolet", label="Classification Accuracy")
    ax.set_xlabel(f"Distance to Threshold ({threshold_low:.2f})")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy vs Distance to Class Threshold")
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_ylim(0, 105)
    
    plt.tight_layout()
    fig.savefig(os.path.join(save_path, "confidence_correlation_analysis.jpg"), dpi=150)
    plt.close()
    logging.info(f"Confidence correlation plot saved to {save_path}/confidence_correlation_analysis.jpg")


# ============================================================
# AGGREGATED ROC
# ============================================================
def plot_aggregated_roc(val_outs, save_path, hparams):
    """
    Plot ROC curve aggregated over all folds.
    Concatenates predictions and labels from all val_outs.
    """
    if not val_outs:
        return

    # Concatenate all predictions and labels
    all_preds_full = np.concatenate([vo["preds_full"] for vo in val_outs], axis=0)
    all_labels = np.concatenate([vo["labels"] for vo in val_outs], axis=0)
    all_delta = np.concatenate([vo["delta"] for vo in val_outs], axis=0)
    all_delta_std = np.concatenate([vo["delta_std"] for vo in val_outs], axis=0)
    all_regressed = np.concatenate([vo["regressed"] for vo in val_outs], axis=0)
    all_gps_before = np.concatenate([vo["gps_before"] for vo in val_outs], axis=0) if all(vo["gps_before"] is not None for vo in val_outs) else None

    num_classes = hparams["num_classes"]
    target_names = (
        ["Amélioration", "Aggravation"] if num_classes == 2
        else ["Amélioration", "Stabilisation", "Aggravation"]
    )

    ordinal_pred = torch.from_numpy(all_preds_full)

    # Compute ROC
    roc_thresholds = compute_rocCurve(
        ordinal_pred, all_labels,
        all_delta, all_delta_std,
        num_classes, target_names,
        all_regressed, hparams,
        os.path.join(save_path, "val_rmse"), save_path, all_gps_before,
    )

    if ordinal_pred.shape[-1] == 1:
        auc_w  = BinaryAUROC()
    else:
        auc_w   = MulticlassAUROC(num_classes=ordinal_pred.shape[-1], average="weighted")
    auc_value     = auc_w(ordinal_pred, torch.tensor(all_labels))
    logging.info(f"Validation AUC overall: {np.round(auc_value, decimals=4)}")
    # Aggregated regression figures kept commented out for later reuse:
    # sorted_data = sorted(zip(all_delta, all_regressed, all_delta_std))
    # all_delta_sorted, all_regressed_sorted, all_delta_std_sorted = (
    #     np.array(a).flatten() for a in zip(*sorted_data)
    # )
    # plot_deltagps_preds(all_delta_sorted, all_delta_std_sorted, all_regressed_sorted, save_path, hparams, "cls", "aggregated")
    return auc_value

# ============================================================
# CSV OUTPUT
# ============================================================
def save_csv(csv_rows, csv_base_keys, save_path, seed=None) -> None:
    """Write per-prediction rows to a CSV file at save_path/predictions_{seed}.csv."""
    fname = f"predictions_{seed}.csv" if seed is not None else "predictions.csv"
    csv_path = os.path.join(save_path, fname)
    # Regression-oriented fields kept for later reuse:
    # header = (
    #     ["ipp", "session_id_curr", "session_id_next", "n_cycles", "delta_t", "side", "traitement"]
    #     + (csv_base_keys or [])
    #     + ["gps_before", "gps_after", "gps_predicted", "error",
    #        "deltaGPS_true", "deltaGPS_pred",
    #        "Predicted label", "True label", "Confidence"]
    # )
    header = (
        ["ipp", "session_id_curr", "session_id_next", "n_cycles", "delta_t", "side", "traitement"]
        + (csv_base_keys or [])
        + ["gps_before", "gps_after",
           "deltaGPS_true",
           "Predicted label", "True label", "Confidence"]
    )
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        for row in csv_rows:
            writer.writerow({k: row.get(k) for k in header})


def save_conf_matrix(matrices, save_path, hparams, adjusted=False) -> None:
    """
    Save a seaborn heatmap of the confusion matrix as a PNG file.
    If adjusted=True, the filename is confusion_matrix_adjusted.png.
    """
    class_names = (
        ["Amélioration", "Stabilisation", "Aggravation"]
        if hparams["num_classes"] == 3
        else ["Amélioration", "Aggravation"]
    )
    format = ".2g" if hparams["soft_labels"] else "d"
    df_cm = pd.DataFrame(matrices, index=class_names, columns=class_names)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(df_cm, annot=True, fmt=format, cmap="Blues",
                linewidths=0.5, linecolor="gray", ax=ax)
    ax.set_title("Matrice de confusion", fontsize=14, pad=12)
    ax.set_ylabel("Vraie classe", fontsize=12)
    ax.set_xlabel("Classe prédite", fontsize=12)
    ax.xaxis.set_label_position("bottom")
    ax.xaxis.tick_bottom()
    plt.tight_layout()
    fname = "confusion_matrix_adjusted.png" if adjusted else "confusion_matrix.png"
    fig.savefig(os.path.join(save_path, fname), dpi=150)
    plt.close()


def make_csv(csv_rows, csv_base_keys, batch, mgbl, mgbr, mgal, mgar,
             y_reg, pred_labels, confidence, targets,
             tabular_left=None, tabular_right=None):
    """
    Append one row per side per sample in the batch to csv_rows.
    Each row contains patient metadata, GPS before/after values, predicted
    GPS, prediction error, and both true and predicted labels.

    Returns:
        Updated (csv_rows, csv_base_keys) tuple.
    """
    if csv_base_keys is None:
        try:
            csv_base_keys = [k for k in batch["current"]["base_info"]
                             if k not in EXCLUDED_BASE]
        except Exception:
            csv_base_keys = []

    pair_info      = batch["pair_info"]
    n_cycles_left  = batch["current"]["left"]["left_kinematics_count"]
    n_cycles_right = batch["current"]["right"]["right_kinematics_count"]
    gpb_l, gpb_r   = np.asarray(mgbl), np.asarray(mgbr)
    gpa_l, gpa_r   = np.asarray(mgal), np.asarray(mgar)
    B = len(gpb_l)
    n_total = tabular_left.shape[1] if tabular_left is not None else 0

    def _feature_coverage(tabular, i):
        """Retourne 'x/y' features présentes pour le patient i."""
        if tabular is None or n_total == 0:
            return "N/A"
        row = tabular[i].detach().cpu()
        n_present = int((row != -999.0).sum().item())
        return f"{n_present}/{n_total}"

    def _base_row(i: int) -> dict:
        row = {
            "ipp":             pair_info["ipp"][i],          # <-- ajouté
            "session_id_curr": pair_info["session_id_curr"][i],
            "session_id_next": pair_info["session_id_next"][i],
            "delta_t":         pair_info["delta_t"][i].item(),
            "traitement":      pair_info["traitement"][i].item(),
        }
        for key in csv_base_keys:
            val = batch["current"]["base_info"][key]
            try:
                v = val[i].detach().cpu().numpy() if isinstance(val, torch.Tensor) else val[i]
                if getattr(v, "shape", ()) == ():
                    v = v.item()
            except Exception:
                v = None
            row[key] = v
        return row

    def _gps_fields(gps_b, gps_a, reg, pred, confidence, tgt) -> dict:
        # Regression-oriented fields kept for later reuse:
        # return {
        #     "gps_before":      round(float(gps_b), 3),
        #     "gps_after_true":  round(float(gps_a), 3),
        #     "gps_predicted":   round(float(gps_b + reg), 3),
        #     "error":           round(float(gps_a - (gps_b + reg)), 3),
        #     "deltaGPS_true":   round(float(gps_a - gps_b), 3),
        #     "deltaGPS_pred":   round(float(reg), 3),
        #     "Predicted label": int(pred),
        #     "Confidence":      round(float(confidence), 4),
        #     "True label":      int(tgt),
        # }
        return {
            "gps_before":      round(float(gps_b), 3),
            "gps_after_true":  round(float(gps_a), 3),
            "deltaGPS_true":   round(float(gps_a - gps_b), 3),
            "Predicted label": int(pred),
            "Confidence":      round(float(confidence), 4),
            "True label":      int(tgt),
        }

    for i in range(B):
        csv_rows.append({
            **_base_row(i), "side": "left", "n_cycles": n_cycles_left[i].item(),
            "n_features": _feature_coverage(tabular_left, i),
            **_gps_fields(gpb_l[i], gpa_l[i], y_reg[i], pred_labels[i], confidence[i], targets[i]),
        })
    for i in range(B):
        csv_rows.append({
            **_base_row(i), "side": "right", "n_cycles": n_cycles_right[i].item(),
            "n_features": _feature_coverage(tabular_right, i),
            **_gps_fields(gpb_r[i], gpa_r[i], y_reg[B+i], pred_labels[B+i], confidence[B+i], targets[B+i]),
        })

    return csv_rows, csv_base_keys


def make_session_summary_csv(csv_rows, output_path):
    """
    Build a per-session summary from the flat csv_rows (one row per side).
    For each session the summary contains:
      - Per-side true/predicted labels, GPS values, and correctness flags.
      - n_sides_correct: number of sides predicted correctly (0, 1, or 2).
      - true_label_disagree: 1 if both sides have different true labels.
    Sessions with the fewest correct sides (and most disagreement) are sorted first.
    """
    df = pd.DataFrame(csv_rows)
    df["correct"] = (df["Predicted label"] == df["True label"]).astype(int)

    # Regression-oriented columns kept for later reuse:
    # values = ["True label", "correct", "deltaGPS_true", "deltaGPS_pred", "error",
    #           "gps_before", "gps_after_true", "n_features"]
    sides = df.pivot_table(
        index   = ["session_id_curr", "session_id_next", "delta_t",
                   "traitement", "age", "sexe"],
        columns = "side",
        values  = ["True label", "correct",
                   "deltaGPS_true",
                   "gps_before", "gps_after_true",
                   "n_features"],
        aggfunc = "first",
    )
    sides.columns = ["_".join(col) for col in sides.columns]
    sides         = sides.reset_index()

    correct_left  = sides.get("correct_left",  pd.Series(0, index=sides.index))
    correct_right = sides.get("correct_right", pd.Series(0, index=sides.index))
    sides["n_sides_correct"] = correct_left.fillna(0) + correct_right.fillna(0)

    sides["true_label_disagree"] = (
        sides.get("True label_left",  pd.Series(np.nan, index=sides.index)) !=
        sides.get("True label_right", pd.Series(np.nan, index=sides.index))
    ).astype(int)

    sides = sides.sort_values(["n_sides_correct"], ascending=[True])
    sides.to_csv(output_path, index=False)
    return sides


# ============================================================
# CROSS-VALIDATION SPLITS
# ============================================================
def _make_labels(y, hparams) -> np.ndarray:
    """Convert a GPS delta array to integer class labels using hparams thresholds."""
    labels      = np.zeros_like(y)
    low, high   = float(hparams["low"]), float(hparams["high"])
    if hparams["num_classes"] == 2:
        labels[y >= low] = 1
    else:
        labels[y >= low] = 1
        labels[y >  high] = 2
    return labels


def setup_split_newdeltagps(pairs: list, hparams: dict,
                             test_size: float = 0.2, save_path: str = None) -> dict:
    """
    Create train/val splits from a list of pair dicts, stratified by GPS delta
    class and grouped by patient IPP to prevent data leakage.
    Uses StratifiedGroupKFold for nb_folds > 1, else GroupShuffleSplit.
    Optionally saves the split list to save_path/folds.pkl.

    Returns:
        dict with keys 'splits' (list of (train_idx, val_idx) tuples) and 'labels'.
    """
    X        = np.zeros(len(pairs))
    y        = np.array([np.mean([p["left_deltagps"], p["right_deltagps"]]) for p in pairs])
    patients = np.array([p["ipp"] for p in pairs])
    labels   = _make_labels(y, hparams)

    if hparams["nb_folds"] > 1:
        kf         = StratifiedGroupKFold(n_splits=hparams["nb_folds"], shuffle=True,
                                          random_state=hparams["seed"])
        split_list = list(kf.split(X, labels, groups=patients))
    else:
        gss        = GroupShuffleSplit(n_splits=1, test_size=test_size,
                                       random_state=hparams["seed"])
        split_list = list(gss.split(X, y, groups=patients))

    #if save_path:
    #    joblib.dump(split_list, os.path.join(save_path, "folds.pkl"))
    return {"splits": split_list, "labels": labels}


def setup_split_deltagps(dataset, hparams: dict,
                          test_size: float = 0.2, save_path: str = None) -> list:
    """
    Legacy split helper for the older dataset format that stores pairs directly
    on the dataset object. Mirrors setup_split_newdeltagps but reads pairs from
    dataset.pairs and uses patient_id instead of ipp.

    Returns:
        List of (train_idx, val_idx) tuples.
    """
    X        = np.zeros(len(dataset.pairs))
    y        = np.array([v for p in dataset.pairs for v in [p["left_deltagps"], p["right_deltagps"]]])
    patients = np.array([p["patient_id"] for p in dataset.pairs])
    labels   = _make_labels(y, hparams)

    if hparams["nb_folds"] > 1:
        kf    = StratifiedGroupKFold(n_splits=hparams["nb_folds"], shuffle=True,
                                     random_state=hparams["seed"])
        split = list(kf.split(X, labels, groups=patients))
    else:
        gss   = GroupShuffleSplit(n_splits=1, test_size=test_size,
                                  random_state=hparams["seed"])
        split = list(gss.split(X, y, groups=patients))

    if save_path:
        joblib.dump(split, os.path.join(save_path, "folds.pkl"))
    return split