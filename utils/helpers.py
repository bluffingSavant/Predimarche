from sklearn.metrics import * 
import torch
import logging
import numpy as np
from dataset.SessionDataset import collate_pair_fn_full
from torch.utils.data import DataLoader, Subset
import os
from utils.constants import *
from tqdm import tqdm

import matplotlib.pyplot as plt   
from utils.ordinal_utils import *

def prepare_data_loaders(dataset, train_idx, val_idx,
                         batch_size):
    from dataset.SessionPairDataset import collate_pair_fn
    train_set = Subset(dataset, train_idx)
    val_set = Subset(dataset, val_idx)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              collate_fn=lambda batch: collate_pair_fn(batch))
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            collate_fn=lambda batch: collate_pair_fn(batch))
    return train_loader, val_loader


def early_stopping(val_loss, best_val_loss, best_epoch, best_state, delta, patience, epoch, model):
    early_stop = False
    if val_loss < best_val_loss - delta:
        best_val_loss = val_loss
        best_epoch = epoch
        best_state = model.state_dict()
    elif epoch - best_epoch >= patience:
        logging.info(f"Early stopping à l'epoch {epoch} (meilleur à {best_epoch})")
        early_stop = True
    return early_stop, best_val_loss, best_epoch, best_state

    
def adaptive_tresholds(probs, thresholds):
    mask = probs >= thresholds  # (N, C) bool
    masked_probs = probs.clone()
    masked_probs[~mask] = -torch.inf
    pred_classes = masked_probs.argmax(dim=-1)

    # fallback si aucune classe ne passe le seuil
    no_class = ~mask.any(dim=-1)
    pred_classes[no_class] = probs[no_class].argmax(dim=-1)
    return pred_classes


def gen_gps_dataloaders(X_train_scaled, y_train_scaled, X_val_scaled, y_val_scaled, side_train, side_val, batch_size):
    from dataset.GPSDataset import KinematicDataset
    train_ds = KinematicDataset(X_train_scaled, y_train_scaled, side_train)
    val_ds = KinematicDataset(X_val_scaled, y_val_scaled, side_val)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    return train_loader, val_loader

def gen_dataloaders(dataset, train_idx, val_idx, batch_size):
    from dataset.SessionPairDataset import collate_pair_fn
    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=batch_size, shuffle=True, collate_fn=collate_pair_fn)
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=batch_size, shuffle=False, collate_fn=collate_pair_fn)
    return train_loader, val_loader

def reset_weights(m):
    for layer in m.children():
        if hasattr(layer, "reset_parameters") or isinstance(m, torch.nn.Linear):
            layer.reset_parameters()
    return m

from utils.joint_utils import GPS_INDICES, MGPS_INDICES


from collections import Counter

def block_masking(valid_mask: torch.Tensor, mask_ratio=0.35, min_block_size=1, max_block_size=10) -> torch.Tensor:
    """
    Create block-wise mask (pt_mask) for pretraining.
    valid_mask: (B, N) boolean where True indicates valid positions that can be masked.
    """
    B, N = valid_mask.shape
    pt_mask = torch.zeros_like(valid_mask, dtype=torch.bool)
    for b in range(B):
        valid_idx = torch.where(valid_mask[b])[0]
        if valid_idx.numel() == 0:
            continue
        num_valid = int(valid_idx.numel())
        target_masked = int(num_valid * mask_ratio)
        masked_count = 0
        while masked_count < target_masked:
            block_size = int(torch.randint(min_block_size, max_block_size + 1, (1,)).item())
            if num_valid - block_size <= 0:
                break
            start = int(torch.randint(0, num_valid - block_size + 1, (1,)).item())
            block = valid_idx[start:start + block_size]
            pt_mask[b, block] = True
            masked_count += block_size
            if masked_count >= target_masked:
                break
    return pt_mask

def millify(n):
    millnames = ['', 'K', 'M', 'B', 'T']
    n = float(n)
    millidx = max(0, min(len(millnames) - 1,
                         int(np.floor(0 if n == 0 else np.log10(abs(n)) / 3))))
    return '{:.0f}{}'.format(n / 10 ** (3 * millidx), millnames[millidx])

from utils.data_augmentation import *

def pretrain_epoch(encoder, kin_head, dataloader, optimizer, scheduler, device,
                   dataset, hparams):
    if int(hparams.get("num_classes", 2)) != 2:
        raise ValueError("KinematicsOnlyHead pretraining currently supports binary classification only.")
    encoder.train()
    kin_head.train()
    total_loss = 0
    criterion = torch.nn.BCEWithLogitsLoss()
    for batch in dataloader:
        optimizer.zero_grad()

        encoded_sides = []
        labels = []
        for side in ("left", "right"):
            side_batch = batch["current"][side]
            kin = side_batch[f"{side}_kinematics"].to(device)
            counts = side_batch[f"{side}_kinematics_count"].to(device).long()
            valid_mask = (
                torch.arange(kin.shape[1], device=device).unsqueeze(0)
                < counts.unsqueeze(1)
            )

            stats = dataset.kin_stats_left if side == "left" else dataset.kin_stats_right
            if stats:
                mean = stats["mean"].to(device)
                std = stats["std"].to(device)
                kin = (kin - mean[None, None, :, None]) / std[None, None, :, None]

            encoded_sides.append((kin, valid_mask))
            labels.append(torch.tensor(
                [int(value >= float(hparams["low"]))
                 for value in batch["pair_info"][f"{side}_deltagps"]],
                dtype=torch.float32,
                device=device,
            ))

        losses = []
        for (kin, valid_mask), side_labels in zip(encoded_sides, labels):
            encoded = encoder.encode(kin, ~valid_mask)
            logits = kin_head(encoded, valid_mask).squeeze(-1)
            losses.append(criterion(logits, side_labels))

        loss = torch.stack(losses).mean()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)


@torch.no_grad()
def validate_pretrain_epoch(encoder, kin_head, dataloader, device, dataset, hparams):
    """Evaluate the kinematics-only head on the fold validation pairs."""
    encoder.eval()
    kin_head.eval()
    criterion = torch.nn.BCEWithLogitsLoss()
    total_loss = 0.0

    for batch in dataloader:
        losses = []
        for side in ("left", "right"):
            side_batch = batch["current"][side]
            kin = side_batch[f"{side}_kinematics"].to(device)
            counts = side_batch[f"{side}_kinematics_count"].to(device).long()
            valid_mask = (
                torch.arange(kin.shape[1], device=device).unsqueeze(0)
                < counts.unsqueeze(1)
            )

            stats = dataset.kin_stats_left if side == "left" else dataset.kin_stats_right
            if stats:
                mean = stats["mean"].to(device)
                std = stats["std"].to(device)
                kin = (kin - mean[None, None, :, None]) / std[None, None, :, None]

            labels = torch.tensor(
                [int(value >= float(hparams["low"]))
                 for value in batch["pair_info"][f"{side}_deltagps"]],
                dtype=torch.float32,
                device=device,
            )
            encoded = encoder.encode(kin, ~valid_mask)
            logits = kin_head(encoded, valid_mask).squeeze(-1)
            losses.append(criterion(logits, labels))

        total_loss += torch.stack(losses).mean().item()

    return total_loss / len(dataloader)


from utils.gps_utils import compute_gps, compute_mgps, LEFT_REF, RIGHT_REF
def init_data(data, side, mGPS=False):
        compute = compute_mgps if mGPS else compute_gps
        features = MGPS_INDICES if mGPS else GPS_INDICES
        if side == "L":
            x_ref = LEFT_REF.T[features, :]
        elif side == "R":
            x_ref = RIGHT_REF.T[features, :]

        # --- Sélection du côté (filtrage global) ---
        if side != "both":
            side_filter = data["side"] == side
            kinematics_all = data["kinematics"][side_filter]
            session_ids = data["ids"][side_filter]
            dates = data["date"][side_filter]
            sides = data["side"][side_filter]
            etiologies = data["etiology"][side_filter]

            # Données pour le calcul GPS
            X = kinematics_all[:, features, :]
            gps = compute(X, x_ref)
        else:
            # Cas BOTH : on traite les deux côtés séparément
            left_filter = data["side"] == "L"
            right_filter = data["side"] == "R"

            # --- Côté gauche ---
            x_ref_L = LEFT_REF.T[features, :]
            kinematics_left = data["kinematics"][left_filter]
            X_L = kinematics_left[:, features, :]
            gps_L = compute(X_L, x_ref_L)

            # --- Côté droit ---
            x_ref_R = RIGHT_REF.T[features, :]
            kinematics_right = data["kinematics"][right_filter]
            X_R = kinematics_right[:, features, :]
            gps_R = compute(X_R, x_ref_R)
            # --- Regroupement ---
            kinematics_all = np.concatenate([kinematics_left, kinematics_right], axis=0)
            gps = np.concatenate([gps_L, gps_R], axis=0)
            session_ids = np.concatenate([data["ids"][left_filter], data["ids"][right_filter]])
            dates = np.concatenate([data["date"][left_filter], data["date"][right_filter]])
            sides = np.concatenate([data["side"][left_filter], data["side"][right_filter]])
            etiologies = np.concatenate([data["etiology"][left_filter], data["etiology"][right_filter]])
        return gps, session_ids, dates, sides, etiologies, kinematics_all

def log_results(epoch, train_metrics, val_metrics, models, patience, losses, best_metrics, hparams):
    earlyStop = False
    if epoch == 1 or epoch % 5 == 0:
        if hparams["w_reg"] > 0:
            tqdm.write(f"Epoch {epoch:03d} (Best: {best_metrics['epoch']:03d}, {best_metrics['val_acc']:.4f}, {best_metrics['val_loss']:.4f}) | Train Loss: {losses['train_loss']:.4f} | Val: {losses['val_loss']:.4f} | Cls: {losses['cls_loss']:.4f} | Reg: {losses['reg_loss']:.4f} | Train Acc: {train_metrics['balanced_acc']:.4f} | Val Acc: {val_metrics['balanced_acc']:.4f} | Train RMSE: {train_metrics['rmse']:.4f} | Val RMSE: {val_metrics['rmse']:.4f}")
        else:
            tqdm.write(f"Epoch {epoch:03d} (Best: {best_metrics['epoch']:03d}, {best_metrics['val_acc']:.4f}, {best_metrics['val_loss']:.4f}) | Train Loss: {losses['train_loss']:.4f} | Val: {losses['val_loss']:.4f} | Train Acc: {train_metrics['balanced_acc']:.4f} | Val Acc: {val_metrics['balanced_acc']:.4f}")
    if losses["val_loss"] < best_metrics["val_loss"]:
        best_metrics["val_acc"] = val_metrics["balanced_acc"]
        best_metrics["val_loss"] = losses["val_loss"]
        best_metrics["rmse"] = val_metrics["rmse"]
        best_metrics["epoch"] = epoch
        for key in models.keys():
            best_metrics[f"state_{key}"] = models[key].state_dict()
    elif epoch - best_metrics["epoch"] >= patience:
        #tqdm.write(f"Early stopping at epoch {epoch} (best {best_metrics['epoch']})")
        earlyStop = True
    return earlyStop, best_metrics



def pretrain(hparams, encoder, kin_head, train_loader, val_loader, dataset, save_path, device):
    from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
    optimizer_pt = torch.optim.AdamW(
        list(encoder.parameters()) + list(kin_head.parameters()),
        lr=hparams["lr_pretrain"],
        weight_decay=1e-4,
    )

    logging.info("Pre-training encoder.")
    scheduler = ReduceLROnPlateau(
        optimizer_pt,
        mode="min",
        factor=0.5,
        patience=int(hparams["patience"])//2,
        min_lr=1e-7
    )
    
    """torch.optim.lr_scheduler.OneCycleLR(
                                                optimizer_pt, max_lr=1e-3, 
                                                steps_per_epoch=len(train_loader), 
                                                epochs=int(hparams["n_epochs_pt"]), pct_start=0.1
                                                    )"""
    
    patience = int(hparams.get("patience_pretrain", hparams.get("patience", 20)))
    min_delta = float(hparams.get("min_delta_pretrain", 0.0))
    best_val_loss = float("inf")
    best_epoch = 0
    best_encoder_state = None
    best_head_state = None

    for epoch in tqdm(range(1, int(hparams["n_epochs_pt"])+ 1)):
        loss = pretrain_epoch(
            encoder, kin_head, train_loader, optimizer_pt, scheduler,
            device, dataset, hparams,
        )
        val_loss = validate_pretrain_epoch(
            encoder, kin_head, val_loader, device, dataset, hparams,
        )
        scheduler.step(val_loss)

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_epoch = epoch
            best_encoder_state = {
                key: value.detach().cpu().clone()
                for key, value in encoder.state_dict().items()
            }
            best_head_state = {
                key: value.detach().cpu().clone()
                for key, value in kin_head.state_dict().items()
            }
        
        if epoch % 10 == 0:
            tqdm.write(
                f"Pretrain Epoch {epoch:03d} | Train Loss: {loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | Best Epoch: {best_epoch:03d}"
            )
        if epoch - best_epoch >= patience:
            logging.info(
                f"Pretraining early stopping at epoch {epoch}; "
                f"best epoch was {best_epoch}."
            )
            break

    if best_encoder_state is None:
        raise RuntimeError("Pretraining did not produce a valid checkpoint.")
    encoder.load_state_dict(best_encoder_state)
    kin_head.load_state_dict(best_head_state)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(encoder.state_dict(), save_path)
    logging.info(f"Encoder pretrained and saved to {save_path}.")
             
def visualize_reconstruction(encoder, batch, device, save_path, epoch, sample_idx=0):
    encoder.eval()
    with torch.no_grad():

        m0 = batch["kinematics_Si"].to(device)  # (B, N, C, T)
        valid_mask = (batch["pre_mask"].to(device) == 0)
        # On génère un masking pour le pretraining
        pt_mask = block_masking(
            valid_mask,
            mask_ratio=0.25,
            min_block_size=3,
            max_block_size=10
        )

        reconstructed = encoder.forward_pretrain(
            m0,
            pt_mask=pt_mask,
            mask=valid_mask
        )

        i = sample_idx
        B, N, C, T = m0.shape

        fig, axes = plt.subplots(C, 1, figsize=(12, 3*C))
        if C == 1:
            axes = [axes]

        for f in range(C):

            original = m0[i, 0, f].cpu().numpy()
            recon    = reconstructed[i, 0, f].cpu().numpy()

            axes[f].plot(original, label="Original", linewidth=2)
            axes[f].plot(recon, label="Reconstruit", linestyle="--")

            axes[f].set_title(f"Feature {f} | Patch {0}")
            axes[f].legend()

        plt.suptitle(f"Epoch {epoch} - Sample {i}")
        plt.tight_layout()
        plt.savefig(os.path.join(save_path,f"valid_patch_epoch{epoch:03d}_sample{i}.png"))
        plt.close()
