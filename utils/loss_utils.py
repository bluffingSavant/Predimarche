import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment
import numpy as np
from utils.joint_utils import GPS_INDICES
from utils.gps_utils import LEFT_REF, RIGHT_REF

def weighted_mse_loss(predictions, targets, mask=None, weights=None, use_weight_penalty=False):
    mse = torch.mean((predictions - targets) ** 2, dim=(1,2))  # [n_cycles]
    #if use_weight_penalty and weights is not None:
    #    loss = torch.sum(mse * weights) / torch.sum(weights)
    #else:
    loss = torch.mean(mse)
    return loss

def match_and_reorder_tensor(pred, target, mask, method="hungarian"):
    """
    Aligne les séquences target et pred en utilisant Hungarian ou soft matching.
    
    Args:
        pred, target: (B, M, C, T)
        mask: (B, M) indique les cycles valides (1=True)
        method: "hungarian" | "soft"
    Returns:
        pred_sorted, target_sorted, new_mask  (tensors paddés à M_max)
    """
    B, M, C, T = pred.shape
    device = pred.device
    target = target.to(device=device)
    mask = mask.to(device=device)
    pred_sorted_all, target_sorted_all, new_mask_all = [], [], []

    for b in range(B):
        M_valid = int(mask[b].sum().item())  # un vrai entier
            
        if M_valid == 0:
            pred_sorted_all.append(torch.zeros((M, C, T), device=device))
            target_sorted_all.append(torch.zeros((M, C, T), device=device))
            new_mask_all.append(torch.zeros(M, dtype=torch.bool, device=device))
            continue

        pred_valid = pred[b, :M_valid]      # (M_valid, C, T)
        target_valid = target[b, :M_valid]  # (M_valid, C, T)

        # ---- Calcul de la matrice de distance ----
        dists = ((pred_valid[:, None] - target_valid[None, :]) ** 2).mean(dim=(2, 3))  # (M_valid, M_valid)

        if method == "hungarian":
            row_ind, col_ind = linear_sum_assignment(dists.detach().cpu().numpy())
            #print("==========================")
            #print(row_ind)
            #print(col_ind)
        elif method == "soft":
            row_ind = torch.arange(M_valid)
            col_ind = dists.argmin(dim=1).cpu().numpy()
        else:
            raise ValueError("method doit être 'hungarian' ou 'soft'")
        pred_sorted = pred_valid[row_ind]         # ordre des prédictions = ordre Hungarian
        target_sorted = target_valid[col_ind]
        pad_len = M - M_valid
        if pad_len > 0:
            pad_pred = torch.zeros((pad_len, C, T), device=device)
            pad_target = torch.zeros((pad_len, C, T), device=device)
            pred_sorted = torch.cat([pred_sorted, pad_pred], dim=0)
            target_sorted = torch.cat([target_sorted, pad_target], dim=0)
        pred_sorted_all.append(pred_sorted)
        target_sorted_all.append(target_sorted)

        mask_b = torch.zeros(M, dtype=torch.bool, device=device)
        mask_b[:M_valid] = True
        new_mask_all.append(mask_b)
    pred_sorted = torch.stack(pred_sorted_all, dim=0)
    target_sorted = torch.stack(target_sorted_all, dim=0)
    new_mask = torch.stack(new_mask_all, dim=0)
    return pred_sorted, target_sorted, new_mask

def combined_loss(predictions, targets, mask=None, sides=None):
    predictions, targets, post_mask = match_and_reorder_tensor(predictions, targets, mask, method="hungarian")
    mse = weighted_mse_loss(predictions, targets)
    shape = shape_loss_fn(predictions, targets)
    smoothness = smoothness_loss_fn(predictions)
    diversity_loss = diversity_loss_fn(predictions,targets)
    gps_loss = gps_loss_fn(predictions, targets, post_mask, sides=sides)
    loss_dict = {
        "mse": 2*mse.item(),"shape": shape.item(),
        "smoothness": 20*smoothness.item(),"diversity": 10*diversity_loss.item(), "gps": 2*gps_loss.item()}
    return 2*mse + shape + 20*smoothness + 10*diversity_loss + 2*gps_loss, loss_dict, predictions, targets

def smoothness_loss_fn(pred, post_mask, delta=0.2):
    """
    pred: (B, M, C, T)
    post_mask: (B, M)
    """
    mask = post_mask.unsqueeze(-1).unsqueeze(-1)  # (B, M, 1, 1)
    pred_masked = pred * mask  # (B, M, C, T)
    
    diff = pred_masked[:, :, :, 1:] - pred_masked[:, :, :, :-1]  # (B, M, C, T-1)
    target_diff = torch.zeros_like(diff)
    
    # Normalisation par le nombre de cycles valides
    valid_count = post_mask.sum()  # nombre total de cycles valides dans le batch
    if valid_count == 0:
        return torch.tensor(0.0, device=pred.device)
    
    loss = nn.functional.huber_loss(diff, target_diff, delta=delta, reduction='sum')
    return loss / valid_count

def diversity_loss_fn(pred, post_mask, target=None, per_channel=True):
    """
    pred: (B, M, C, T)
    post_mask: (B, M)
    target: (B, M, C, T), optionnel
    """
    mask = post_mask.unsqueeze(-1).unsqueeze(-1)  # (B, M, 1, 1)
    
    # Calculer la variance pour chaque sample du batch séparément
    loss_total = 0.0
    valid_samples = 0
    
    for b in range(pred.shape[0]):
        valid_mask = post_mask[b]  # (M,)
        if valid_mask.sum() <= 1:
            continue
        
        pred_valid = pred[b][valid_mask]  # (M_valid, C, T)
        
        if per_channel:
            var_pred = pred_valid.var(dim=0, unbiased=False).mean(dim=-1)  # (C,)
            if target is not None:
                target_valid = target[b][valid_mask]
                var_target = target_valid.var(dim=0, unbiased=False).mean(dim=-1)
                loss_b = nn.functional.mse_loss(var_pred, var_target)
            else:
                loss_b = -var_pred.mean()
        else:
            var_pred = pred_valid.var(dim=0, unbiased=False).mean()
            if target is not None:
                target_valid = target[b][valid_mask]
                var_target = target_valid.var(dim=0, unbiased=False).mean()
                loss_b = nn.functional.mse_loss(var_pred, var_target)
            else:
                loss_b = -var_pred
        
        loss_total += loss_b
        valid_samples += 1
    
    if valid_samples == 0:
        return torch.tensor(0.0, device=pred.device)
    
    return loss_total / valid_samples

def shape_loss_fn(pred, target, post_mask):
    """
    pred, target: (B, M, C, T)
    post_mask: (B, M)
    """
    d_pred = pred[:, :, :, 1:] - pred[:, :, :, :-1]  # (B, M, C, T-1)
    d_target = target[:, :, :, 1:] - target[:, :, :, :-1]
    
    # Le masque se broadcast automatiquement
    mask = post_mask.view(post_mask.shape[0], post_mask.shape[1], 1, 1)  # (B, M, 1, 1)
    
    # Calcul de la loss avec masque
    squared_diff = ((d_pred - d_target) ** 2) * mask  # broadcasting automatique
    
    # Normalisation par le nombre de cycles valides
    valid_count = post_mask.sum()
    if valid_count == 0:
        return torch.tensor(0.0, device=pred.device)
    
    loss = squared_diff.sum()
    return loss / (valid_count * pred.shape[2] * (pred.shape[3] - 1))

def vae_loss_fn(pred, target, mu, logvar, post_mask, epoch,
                beta_min=1e-4, beta_max=0.5, tau=40.0, per_channel=True):
    mask = post_mask.unsqueeze(-1).unsqueeze(-1)  # (B,M,1,1)
    pred = pred * mask
    target = target * mask

    B, M, C, T = pred.shape
    if per_channel:
        valid_count_per_channel = mask.sum(dim=(0,1,3))
        mse_per_channel = ((pred - target) ** 2).sum(dim=(0,1,3)) / (valid_count_per_channel * T)
        recon_loss = mse_per_channel.mean()
    else:
        valid_count = mask.sum(dim=(0,1,2,3))
        recon_loss = ((pred - target) ** 2).sum() / (valid_count * T * C)

    # KL per-dim
    kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    kl_per_channel = kl_per_dim.mean(axis=1)
    kl = kl_per_channel.mean()
    beta = beta_schedule(epoch, beta_min=beta_min, beta_max=beta_max, tau=tau)

    #print(f"Recon: {recon_loss.item():.4f}, KL: {kl.item():.4f}, beta={beta:.4f}")
    return recon_loss,  beta*kl

import math
def beta_schedule(epoch, beta_min=1e-2, beta_max=1.0, tau=50.0):
    # exponentielle douce : monte lentement puis converge
    return beta_max * (1 - math.exp(-epoch/ tau)) + beta_min

def conditional_latent_kl_loss(latent_stats, post_mask):
    if latent_stats is None:
        return post_mask.new_zeros((), dtype=torch.float32)

    posterior_mu = latent_stats["posterior_mu"]
    posterior_logvar = latent_stats["posterior_logvar"]
    prior_mu = latent_stats["prior_mu"]
    prior_logvar = latent_stats["prior_logvar"]
    if posterior_mu.ndim != 3:
        raise ValueError("Conditional latent statistics must have shape (B, M, D).")
    expected_shape = (*post_mask.shape, posterior_mu.shape[-1])
    if (
        posterior_mu.shape != expected_shape
        or posterior_logvar.shape != expected_shape
        or prior_mu.shape != expected_shape
        or prior_logvar.shape != expected_shape
    ):
        raise ValueError("Conditional latent statistics must have shape (B, M, D).")
    if post_mask.shape != posterior_mu.shape[:2]:
        raise ValueError("Target mask must match conditional latent batch and cycle dimensions.")

    prior_variance = prior_logvar.exp().clamp_min(1e-8)
    kl_per_dimension = 0.5 * (
        prior_logvar
        - posterior_logvar
        + (
            posterior_logvar.exp()
            + (posterior_mu - prior_mu).square()
        ) / prior_variance
        - 1
    )
    kl_per_cycle = kl_per_dimension.clamp_min(0).mean(dim=-1)
    valid_mask = post_mask.to(kl_per_cycle.dtype)
    return (kl_per_cycle * valid_mask).sum() / valid_mask.sum().clamp_min(1)

def gps_loss_fn(pred, target, post_mask, sides, mean=None, std=None):
    """
    pred, target: (B, M, C, T)
    post_mask: (B, M)
    sides: list de strings ["L", "R", "L", ...]
    If provided, mean and std denormalize the kinematics before GPS calculation.
    """
    if len(sides) != pred.shape[0] or post_mask.shape[0] != pred.shape[0]:
        raise ValueError("GPS side labels and masks must match the prediction batch size.")
    if mean is not None or std is not None:
        if mean is None or std is None:
            raise ValueError("Both kinematic normalization mean and std must be provided.")
        mean = torch.as_tensor(mean, dtype=pred.dtype, device=pred.device).reshape(1, 1, -1, 1)
        std = torch.as_tensor(std, dtype=pred.dtype, device=pred.device).reshape(1, 1, -1, 1)
        if mean.shape[2] != pred.shape[2] or std.shape[2] != pred.shape[2]:
            raise ValueError(
                f"Normalization has {mean.shape[2]} channels, but predictions have {pred.shape[2]}."
            )
        pred = pred * std + mean
        target = target * std + mean

    gps_channels = [0, 1, 2, 3, 4, 5, 6, 9, 10]
    pred = pred[:, :, gps_channels, :]
    target = target[:, :, gps_channels, :]
    references = {
        "L": torch.as_tensor(LEFT_REF.T[GPS_INDICES, :], dtype=pred.dtype, device=pred.device),
        "R": torch.as_tensor(RIGHT_REF.T[GPS_INDICES, :], dtype=pred.dtype, device=pred.device),
    }

    losses = []
    for batch_index, side in enumerate(sides):
        if side not in references:
            raise ValueError(f"Unknown side {side!r}; expected 'L' or 'R'.")
        valid_count = int(post_mask[batch_index].sum().item())
        if valid_count == 0:
            continue

        reference = references[side]
        pred_gps = torch.sqrt(
            (pred[batch_index, :valid_count] - reference).square().mean(dim=(1, 2)) + 1e-8
        )
        target_gps = torch.sqrt(
            (target[batch_index, :valid_count] - reference).square().mean(dim=(1, 2)) + 1e-8
        )
        losses.append(torch.sqrt((pred_gps - target_gps).square().mean() + 1e-8))

    if not losses:
        return pred.new_zeros(())
    return torch.stack(losses).mean()


class VAE_loss(nn.Module):
    def __init__(self, beta_min, beta_max, tau, lam_vae=1, lam_smooth=1, 
                 lam_div=1, lam_shape=1, lam_gps=1, per_channel=True,
                 lam_conditional_kl=1):
        super(VAE_loss, self).__init__()
        self.lam_vae = lam_vae
        self.lam_smooth = lam_smooth
        self.lam_div = lam_div
        self.lam_shape = lam_shape
        self.lam_gps = lam_gps
        self.lam_conditional_kl = float(lam_conditional_kl)
        self.beta_min = float(beta_min)
        self.beta_max = float(beta_max)
        self.tau = float(tau)
        self.per_channel = per_channel
        self.register_buffer("kinematic_mean", torch.empty(0), persistent=False)
        self.register_buffer("kinematic_std", torch.empty(0), persistent=False)

    def set_kinematic_normalization(self, mean, std):
        self.kinematic_mean = torch.as_tensor(
            mean, dtype=torch.float32, device=self.kinematic_mean.device
        ).reshape(-1)
        self.kinematic_std = torch.as_tensor(
            std, dtype=torch.float32, device=self.kinematic_std.device
        ).reshape(-1)
        if self.kinematic_mean.numel() != self.kinematic_std.numel():
            raise ValueError("Kinematic normalization mean and standard deviation must have equal lengths.")

    def forward(
        self, pred, target, mu, logvar, post_mask, sides, epoch,
        latent_stats=None,
    ):
        """
        pred, target: (B, M, C, T)
        post_mask: (B, M)
        sides: list of strings
        """
        # Matching avant calcul des losses
        pred, target, post_mask = match_and_reorder_tensor(pred, target, post_mask, method="hungarian")
        
        recon_loss, kl_loss = vae_loss_fn(
            pred, target, mu, logvar, post_mask, epoch,
            self.beta_min, self.beta_max, self.tau, self.per_channel
        )
        recon_loss = self.lam_vae * recon_loss
        kl_loss = self.lam_vae * kl_loss
        target_kl_loss = (
            self.lam_vae
            * self.lam_conditional_kl
            * beta_schedule(epoch, self.beta_min, self.beta_max, self.tau)
            * conditional_latent_kl_loss(latent_stats, post_mask)
        )
        
        smooth_loss = self.lam_smooth * smoothness_loss_fn(pred, post_mask)
        shape_loss = self.lam_shape * shape_loss_fn(pred, target, post_mask)
        diversity_loss = self.lam_div * diversity_loss_fn(pred, post_mask, target)
        mean = self.kinematic_mean if self.kinematic_mean.numel() else None
        std = self.kinematic_std if self.kinematic_std.numel() else None
        gps_loss = self.lam_gps * gps_loss_fn(
            pred, target, post_mask, sides, mean=mean, std=std
        )
        
        loss_dict = {
            "recon": recon_loss,
            "kl": kl_loss,
            "target_kl": target_kl_loss,
            "shape": shape_loss,
            "smoothness": smooth_loss,
            "diversity": diversity_loss,
            "gps": gps_loss
        }
        
        pred_dict = {
            "y_pred": pred,
            "y_target": target,
            "post_mask": post_mask
        }
        
        return loss_dict, pred_dict

class MyLoss(nn.Module):
    def __init__(self, loss):
        super(MyLoss, self).__init__()
        if loss == "combined":
            self.loss_fn = combined_loss
        elif loss == "vae":
            self.loss_fn = vae_loss_fn
        else:
            raise ValueError(f"Unknown loss: {loss}")

    def forward(self, predictions, targets, **kwargs):
        """
        predictions: torch.Tensor
        targets: torch.Tensor
        kwargs: extra args (mu, logvar, beta, etc.)
        """
        if isinstance(self.loss_fn, nn.Module):
            return self.loss_fn(predictions, targets)

        # Sinon, unpack kwargs dynamiquement
        return self.loss_fn(predictions, targets, **kwargs)
    
class CORALLoss(nn.Module):
    def __init__(self, weight_bce=None, weight_ce=None, num_classes=3):
        super().__init__()
        
        self.bce = nn.BCEWithLogitsLoss(weight=weight_bce)
        self.ce = nn.CrossEntropyLoss(weight=weight_ce)
        self.num_classes = num_classes
    def forward(self, logits, targets):
        if self.num_classes==2:
            return self.bce(logits, targets)
        else:
            return self.ce(logits, targets)

def zero_loss_fn(pred, target, **kwargs):
    w = 1 + 0.5 * torch.abs(target)
    return (w * (target - pred["mu"])**2).mean()

class VarianceAwareLoss(nn.Module):
    def __init__(self, alpha=0.5, lambda_q=0.3, lambda_asym=0.5,
                 quantiles=[0.05, 0.3, 0.7, 0.95],   # médiane → 0.7 pour biaiser vers le positif
                 pos_weight=2.0):                # poids explicite sur les targets positifs
        super().__init__()
        self.alpha       = float(alpha)
        self.lambda_q    = float(lambda_q)
        self.lambda_asym = float(lambda_asym)
        self.quantiles   = quantiles
        self.pos_weight  = float(pos_weight)

    def _sample_weights(self, target):
        """
        Pondération par signe + magnitude.
        Les targets positifs sont sur-pondérés pour corriger le déséquilibre.
        """
        weights = 1.0 + self.alpha * torch.abs(target)
        weights = torch.where(target > 0, weights * self.pos_weight, weights)
        return weights / weights.mean()  # normalisation pour stabilité

    def _quantile_loss(self, pred, target, weights):
        losses = []
        for q in self.quantiles:
            err = target - pred
            losses.append((weights * torch.max(q * err, (q - 1) * err)).mean())
        return sum(losses) / len(losses)

    def _asymmetric_sign_loss(self, pred, target, weights):
        residual = pred - target
        neg_mask = (target < 0).float()
        pos_mask = (target > 0).float()
        loss_neg = nn.functional.relu( residual) * neg_mask
        loss_pos = nn.functional.relu(-residual) * pos_mask
        return (weights * (loss_neg + loss_pos)).mean()

    def forward(self, pred, target):
        pred   = pred.squeeze()
        target = target.squeeze()

        weights = self._sample_weights(target)
        #weights = 1
        rmse      = torch.sqrt((weights * (pred - target) ** 2).mean())
        q_loss    = self._quantile_loss(pred, target, weights)
        asym_loss = self._asymmetric_sign_loss(pred, target, weights)

        return rmse + self.lambda_q * q_loss + self.lambda_asym * asym_loss

class ZeroDistLoss(nn.Module):
    def __init__(self, loss, alpha = 0.1, lambda_q=0.3, lambda_asym=0.4):
        super().__init__()
        if loss=="zero_dist":
            self.loss = zero_loss_fn
        else:
            self.loss = VarianceAwareLoss(alpha, lambda_q, lambda_asym=lambda_asym)

    def forward(self, logits, targets, **kwargs):
        return self.loss(logits["mu"], targets, **kwargs) 

class FocalLoss(nn.Module):
    def __init__(self, weight_ce=None, gamma=2):
        super().__init__()
        self.alpha = weight_ce.to("cuda") if weight_ce is not None else weight_ce
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = nn.functional.cross_entropy(logits, targets, reduction="none", weight=self.alpha)
        pt = torch.exp(-ce)
        loss = ((1 - pt) ** self.gamma) * ce
        return loss.mean()
    

class SoftLoss(nn.Module):
    def __init__(self, margin=0.8, thresholds=(-1.6,1.6), weight_ce=None, num_classes=3): 
        super().__init__()
        self.thresholds = thresholds
        self.margin = margin
        if weight_ce is not None:
            w = torch.tensor(weight_ce, dtype=torch.float32)
        else:
            w = torch.tensor([1.0, 1.0, 1.0])
        self.register_buffer("class_weights", w / w.sum())

    def forward(self, logits, targets):
        soft = soft_labels(targets, self.thresholds, 
                            margin=self.margin)
        log_probs = nn.functional.log_softmax(logits, dim=-1)
        kl = nn.functional.kl_div(log_probs, soft, reduction="none").sum(dim=-1)    # (B,)
        dominant_class  = soft.argmax(dim=-1)                            # (B,)
        sample_weights  = self.class_weights[dominant_class]             # (B,)
        sample_weights  = sample_weights / sample_weights.mean()         # normalise

        return (kl * sample_weights).mean()
    

def soft_labels(delta_gps: torch.Tensor, 
                thresholds=(-1.6,1.6), 
                margin: float = 0.8) -> torch.Tensor: 
    """
    Remplace les labels one-hot par des distributions de probabilité
    dans la zone ±margin autour des seuils.
    
    Ex : deltaGPS = +1.9 (proche du seuil 1.6, marge 0.8)
         → [0.0, 0.19, 0.81]  au lieu de [0, 0, 1]
    """
    low, high = thresholds
    B = delta_gps.shape[0]
    labels = torch.zeros(B, 3, device=delta_gps.device)

    for i, d in enumerate(delta_gps):
        if d < low - margin:                        # Amélioration franche
            labels[i] = torch.tensor([1.0, 0.0, 0.0])
        elif d > high + margin:                     # Aggravation franche
            labels[i] = torch.tensor([0.0, 0.0, 1.0])
        elif low - margin <= d < low:               # Zone ambiguë basse
            alpha = (d - (low - margin)) / margin   # 0→1
            labels[i] = torch.tensor([1 - alpha, alpha, 0.0])
        elif high < d <= high + margin:             # Zone ambiguë haute
            alpha = (d - high) / margin             # 0→1
            labels[i] = torch.tensor([0.0, 1 - alpha, alpha])
        else:                                       # Stabilisation franche
            labels[i] = torch.tensor([0.0, 1.0, 0.0])

    return labels  # (B, 3)