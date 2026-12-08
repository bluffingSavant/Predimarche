"""
lstm_diagnostics.py
Outils de visualisation pour analyser ce qu'apprend le DataEncoderLSTM :
  1. Temporal Attention Weights  — quels timesteps sont sélectionnés
  2. LSTM Hidden States          — ce que chaque neurone suit dans le temps
  3. Gradient Saliency Map       — quels timesteps influencent la classification

Usage (après training, dans train_fold ou en standalone) :
    from xAI.lstm_diagnostics import run_lstm_diagnostics
    run_lstm_diagnostics(models, val_loader, dataset, hparams, keys, device, fold_folder)

Author: Ilias Maoudj
Date: April 2026
"""

import os
import logging

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")           # pas de display — compatible serveur
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from example.pipeline.delta_gps_pipeline import (
    prepare_newencoding_both_sides,
    compute_feats,
    compute_forward,
    count_to_valid_mask,
    fourier_encode_delta_t,
)

# ──────────────────────────────────────────────────────────────
# CHANNEL NAMES  (adapter si besoin)
# ──────────────────────────────────────────────────────────────
CHANNEL_NAMES = [
    "Pelvis X", "Pelvis Y", "Pelvis Z",
    "Hip X", " Hip Y", "Hip Z",
    "Knee_X", "Ankle_X", "Foot Z",
]


# ============================================================
# 1. TEMPORAL ATTENTION WEIGHTS
# ============================================================
def _extract_attention_weights(encoder, x, valid_mask):
    """
    Passe x (B, N, C, T) dans l'encodeur et récupère les poids d'attention
    temporelle appris pour chaque timestep.
    Retourne attn_weights (B, N, T) et entropy (scalaire).
    """
    encoder.eval()
    with torch.no_grad():
        _, attn_weights = encoder.encode(x, ~valid_mask, return_attention=True)
        attn_weights = attn_weights.float()
        entropy = -(attn_weights * attn_weights.log()).sum(dim=-1).mean().item()
    return attn_weights.cpu(), entropy


from matplotlib.collections import LineCollection
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
def plot_temporal_attention(encoder, x, pre_mask, save_path, tag="val", verbose=False):
    """
    Courbes temporelles colorées par poids d'attention, une par canal.
    Args:
        encoder  : DataEncoderLSTM
        x        : (B, N, C, T) tensor
        pre_mask : (B,) nombre de cycles valides
        save_path: dossier de sauvegarde
        tag      : suffixe pour le nom de fichier
    """
    B, N, C, T = x.shape
    x_np = x.cpu().numpy()  # (B, N, C, T)

    valid_mask = (
        count_to_valid_mask(pre_mask, N, x.device)
        if pre_mask is not None
        else torch.ones(B, N, device=x.device, dtype=torch.bool)
    )
    weights, entropy = _extract_attention_weights(encoder, x, valid_mask)
    weights = weights.numpy()  # (B, N, T)

    entropy_max = float(np.log(T))
    if verbose:
        logging.info(
            f"[Attention] Entropie moyenne : {entropy:.3f} / {entropy_max:.3f} "
            f"({'quasi-uniforme' if entropy > 0.95 * entropy_max else 'concentrée'})"
        )

    timesteps = np.arange(T)
    cmap = plt.get_cmap("hot")
    n_show = min(B, 4)

    for b in range(n_show):
        n_valid = int(pre_mask[b].item()) if pre_mask is not None else N

        # Moyenne sur les cycles valides
        mean_signal  = x_np[b, :n_valid].mean(axis=0)   # (C, T)
        mean_weights = weights[b, :n_valid].mean(axis=0) # (T,)
        norm = Normalize(vmin=mean_weights.min(), vmax=mean_weights.max())

        ncols = 3
        nrows = int(np.ceil(C / ncols))
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(5 * ncols, 3.5 * nrows),
                                 facecolor="#555555")
        axes_flat = list(axes.flat) if hasattr(axes, "flat") else [axes]
        for c, ax in enumerate(axes_flat):
            ax.set_facecolor("#555555")
            if c >= C:
                ax.axis("off")
                continue

            y = mean_signal[c]  # (T,)

            # Construire les segments pour LineCollection
            points   = np.array([timesteps, y]).T.reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)

            lc = LineCollection(segments, cmap=cmap, norm=norm, linewidth=2)
            lc.set_array(mean_weights[:-1])  # une couleur par segment
            ax.add_collection(lc)

            ax.set_xlim(timesteps[0], timesteps[-1])
            margin = (y.max() - y.min()) * 0.1 or 0.1
            ax.set_ylim(y.min() - margin, y.max() + margin)
            ax.set_title(f"Channel {c}", fontsize=9, color="white")
            ax.tick_params(colors="white", labelsize=7)
            for spine in ax.spines.values():
                spine.set_edgecolor("#888888")

        # Colorbar partagée
        sm = ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=list(axes_flat), fraction=0.02, pad=0.02)
        cbar.set_label("Normalized Importance", color="white", fontsize=9)
        cbar.ax.yaxis.set_tick_params(color="white")
        plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

        fig.suptitle(
            f"Sample {b}  |  {n_valid} cycles  —  entropie {entropy:.3f} / {entropy_max:.3f}",
            fontsize=11, color="white"
        )
        #plt.tight_layout()

        out = os.path.join(save_path, f"attention_curves_{tag}_sample{b}.png")
        fig.savefig(out, dpi=130, facecolor=fig.get_facecolor())
        plt.close(fig)
        if verbose:
            logging.info(f"[Attention] Sauvegardé: {out}")


def _extract_transformer_cycle_attention(encoder, x, valid_mask, verbose=False):
    """Capture les poids d'attention cycle-to-cycle pour un TransformerEncoder."""
    if not hasattr(encoder, "encoder") or not hasattr(encoder.encoder, "layers"):
        raise ValueError("Encoder does not expose transformer layers for attention extraction")

    attn_maps = []
    captured_masks = {}
    B, N = x.shape[0], x.shape[1]

    def make_mask_pre_hook(layer_idx):
        """Pre-hook sur la TransformerEncoderLayer pour capturer src_key_padding_mask."""
        def hook(module, args, kwargs):
            mask = kwargs.get("src_key_padding_mask", None)
            if mask is None and len(args) > 1:
                mask = args[1]
            captured_masks[layer_idx] = mask
        return hook

    def make_attn_post_hook(layer_idx):
        """Post-hook sur la TransformerEncoderLayer — rappelle self_attn avec need_weights=True."""
        def hook(module, inputs, output):
            src = inputs[0]
            mask = captured_masks.get(layer_idx, None)
            with torch.no_grad():
                _, attn_weights = module.self_attn(
                    src, src, src,
                    key_padding_mask=mask,
                    need_weights=True,
                    average_attn_weights=False,  # (B*nhead, N, N)
                )
            if attn_weights is not None:
                attn = attn_weights.detach().cpu()
                num_heads = module.self_attn.num_heads
                if attn.shape[0] == B * num_heads:
                    attn = attn.view(B, num_heads, N, N)

                # Mise à zéro explicite des cycles paddés
                if mask is not None:
                    pad = mask.cpu()
                    # Convertir en booléen quel que soit le dtype du mask capturé
                    if pad.dtype != torch.bool:
                        pad = pad.bool()
                    attn = attn.masked_fill(pad[:, None, None, :], 0.0)  # sources paddées
                    attn = attn.masked_fill(pad[:, None, :, None], 0.0)  # targets paddées

                attn_maps.append(attn)
        return hook

    handles = []
    for layer_idx, layer in enumerate(encoder.encoder.layers):
        # with_kwargs=True requis pour capturer src_key_padding_mask (PyTorch >= 2.0)
        h1 = layer.register_forward_pre_hook(
            make_mask_pre_hook(layer_idx), with_kwargs=True
        )
        h2 = layer.register_forward_hook(make_attn_post_hook(layer_idx))
        handles.extend([h1, h2])

    try:
        encoder.eval()
        with torch.no_grad():
            encoder.encode(x, ~valid_mask)
        if verbose:
            logging.debug(f"[TransformerAttention] Captured {len(attn_maps)} attention maps")
    finally:
        for h in handles:
            h.remove()

    return attn_maps


def plot_cycle_attention(encoder, x, pre_mask, session_ids, save_path, tag="val", n_show=4,
                         channel_names=None, verbose=False):
    B, N, C, T = x.shape
    valid_mask = (
        count_to_valid_mask(pre_mask, N, x.device)
        if pre_mask is not None
        else torch.ones(B, N, device=x.device, dtype=torch.bool)
    )
    attn_maps = _extract_transformer_cycle_attention(encoder, x, valid_mask)
    os.makedirs(save_path, exist_ok=True)

    if channel_names is None:
        channel_names = [f"Ch{c}" for c in range(C)]

    cycle_cmap = plt.cm.get_cmap("tab20")

    for b in range(min(B, n_show)):
        n_valid = int(valid_mask[b].sum().item())
        signal = x[b].detach().cpu().numpy()  # (N, C, T)
        t_axis = np.arange(T)

        for layer_idx, attn in enumerate(attn_maps):
            if attn.shape[0] != B:
                raise RuntimeError(f"Unexpected attention shape: {attn.shape}")

            # ── Attention map ──────────────────────────────────────────────
            sample_attn = attn[b]
            avg_attn = sample_attn.mean(dim=0) if sample_attn.ndim == 3 else sample_attn
            avg_attn_np = avg_attn.numpy()

            # On garde uniquement la zone valide
            valid_attn = avg_attn_np[:n_valid, :n_valid]
            vmin, vmax = valid_attn.min(), valid_attn.max()

            # ── Layout : heatmap à gauche | grille 3x3 à droite ───────────
            fig = plt.figure(figsize=(18, 10))
            # Deux zones principales : colonne 0 = heatmap, colonne 1 = grille 3x3
            gs_top = fig.add_gridspec(1, 2, width_ratios=[1, 2.5], wspace=0.3)

            # Heatmap
            ax_heat = fig.add_subplot(gs_top[0, 0])
            im = ax_heat.imshow(
                valid_attn, aspect="equal", cmap="viridis",
                vmin=vmin, vmax=vmax,
            )
            ax_heat.set_title(
                f"Attention\nsample {b} — layer {layer_idx}\n[{n_valid}/{N} valid]",
                fontsize=9,
            )
            ax_heat.set_xlabel("Source cycle", fontsize=8)
            ax_heat.set_ylabel("Target cycle", fontsize=8)
            ax_heat.set_yticks(range(n_valid))
            ax_heat.set_yticklabels(range(n_valid), fontsize=4)
            ax_heat.set_xticks(range(n_valid))
            ax_heat.set_xticklabels(range(n_valid), fontsize=4, rotation=90)
            # Plus besoin de lignes rouges non plus
            cbar = fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04)
            cbar.ax.set_ylabel("Attn weight", fontsize=6)
            cbar.ax.tick_params(labelsize=5)

            # Grille 3x3 pour les 9 channels
            gs_signal = gs_top[0, 1].subgridspec(3, 3, wspace=0.3, hspace=0.4)

            for c in range(C):
                row, col = divmod(c, 3)
                ax = fig.add_subplot(gs_signal[row, col])

                for cycle_i in range(n_valid):
                    color = cycle_cmap(cycle_i / max(n_valid, 1))
                    ax.plot(
                        t_axis,
                        signal[cycle_i, c, :],
                        color=color,
                        linewidth=0.7,
                        alpha=0.85,
                    )

                ax.set_title(channel_names[c], fontsize=8)
                ax.set_xlabel("t", fontsize=6)
                ax.tick_params(labelsize=5)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                # Ylabel uniquement sur la colonne de gauche
                if col == 0:
                    ax.set_ylabel("Amplitude", fontsize=7)

            # Légende commune sous toute la figure
            handles = [
                plt.Line2D([0], [0], color=cycle_cmap(i / max(n_valid, 1)),
                           linewidth=1.2, label=str(i))
                for i in range(n_valid)
            ]
            fig.legend(
                handles=handles,
                title="Cycle", title_fontsize=7,
                fontsize=6, loc="lower center",
                ncol=min(n_valid, 16),
                bbox_to_anchor=(0.5, -0.04),
                frameon=False,
            )

            fig.suptitle(
                f"Sample {session_ids[b]} — {n_valid} valid cycles — layer {layer_idx}",
                fontsize=10,
            )
            out = os.path.join(
                save_path, f"cycle_attention_{tag}_sample{b}_layer{layer_idx}.png"
            )
            fig.savefig(out, dpi=130, bbox_inches="tight")
            plt.close(fig)
            if verbose:
                logging.info(f"[TransformerAttention] Sauvegardé: {out}")


# ============================================================
# 2. LSTM HIDDEN STATES
# ============================================================
def plot_lstm_hidden_states(encoder, x, save_path, tag="val",
                            n_neurons=8, cycle_idx=0, verbose=False):
    """
    Courbe temporelle des n_neurons premiers hidden-states LSTM
    pour le cycle cycle_idx du premier sample du batch.

    Args:
        encoder   : DataEncoderLSTM
        x         : (B, N, C, T)
        save_path : dossier de sauvegarde
        tag       : suffixe
        n_neurons : nombre de neurones à afficher
        cycle_idx : index du cycle à visualiser
    """
    B, N, C, T = x.shape
    x_flat = x.permute(0, 1, 3, 2).reshape(B * N, T, C).float()

    encoder.eval()
    with torch.no_grad():
        lstm_out, (h_n, c_n) = encoder.lstm(x_flat)  # (B*N, T, d)
        lstm_out = encoder.lstm_proj(lstm_out)

    # On prend le premier sample, cycle cycle_idx
    flat_idx = 0 * N + cycle_idx          # sample 0, cycle cycle_idx
    acts     = lstm_out[flat_idx].cpu().numpy()     # (T, d)
    raw      = x[0, cycle_idx].cpu().numpy()        # (C, T)

    n_neurons = min(n_neurons, acts.shape[1])
    C_show    = min(C, 3)

    fig = plt.figure(figsize=(14, 3 * (n_neurons + C_show)))
    gs  = gridspec.GridSpec(n_neurons + C_show, 1, hspace=0.05)

    # ── signal brut (premières chaînes) ──
    for ci in range(C_show):
        ax = fig.add_subplot(gs[ci])
        ax.plot(raw[ci], color="steelblue", linewidth=0.8)
        lbl = CHANNEL_NAMES[ci] if ci < len(CHANNEL_NAMES) else f"Ch{ci}"
        ax.set_ylabel(lbl, fontsize=7, rotation=0, labelpad=40)
        ax.axhline(0, color="gray", linewidth=0.4)
        ax.tick_params(labelbottom=False)
        if ci == 0:
            ax.set_title(
                f"LSTM hidden states — Sample 0 / Cycle {cycle_idx}",
                fontsize=10
            )

    # ── neurones LSTM ──
    for ni in range(n_neurons):
        ax = fig.add_subplot(gs[C_show + ni])
        ax.plot(acts[:, ni], color="darkorange", linewidth=0.8)
        ax.set_ylabel(f"h[{ni}]", fontsize=7, rotation=0, labelpad=30)
        ax.axhline(0, color="gray", linewidth=0.4)
        if ni < n_neurons - 1:
            ax.tick_params(labelbottom=False)

    axes_list = fig.get_axes()
    axes_list[-1].set_xlabel("Timestep")
    #plt.tight_layout()
    out = os.path.join(save_path, f"lstm_hidden_states_{tag}.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    if verbose:
        logging.info(f"[HiddenStates] Sauvegardé: {out}")


# ============================================================
# 3. GRADIENT SALIENCY MAP
# ============================================================
def plot_temporal_saliency(models, inputs, hparams, save_path, tag="val",
                            target_class=None, verbose=False):
    """
    Gradient saliency : |∂score_classe / ∂x| moyenné sur B et N.
    Affiche une courbe par canal + la moyenne sur tous les canaux.

    Args:
        models       : dict des modèles (encoder, tab_encoder, film_condition, …)
        inputs       : dict retourné par prepare_newencoding_both_sides
        hparams      : config
        save_path    : dossier de sauvegarde
        tag          : suffixe
        target_class : classe cible (None → classe prédite)
    """
    import torch.backends.cudnn as cudnn
    cudnn_enabled = cudnn.enabled
    cudnn.enabled = False
    # ── mettre tous les modèles en eval sans no_grad ──
    for m in models.values():
        m.eval()

    x          = inputs["x"].float().detach().clone().requires_grad_(True)
    pre_mask   = inputs["pre_mask"]
    tabular    = inputs["tabular"]
    delta_t    = inputs["delta_t_enc"]
    side_idx   = inputs["side_idx"]
    nb_trait   = inputs["nb_traitement"]

    B, N, C, T = x.shape

    # ── forward (avec gradients) ──
    encoder             = models["encoder"]
    tab_encoder         = models.get("tab_encoder")
    film_module         = models.get("film_condition")
    tabular_film_module = models.get("tabular_film_module")

    valid_mask = count_to_valid_mask(pre_mask, N, x.device)
    kinematics = encoder.encode(x, ~valid_mask)

    if hparams.get("condition", False):
        kinematics = film_module(kinematics, delta_t, nb_trait, side_idx)

    if int(hparams.get("tabular_data", 0)) != 0 and tabular is not None:
        tab_vec, missing = tab_encoder(tabular)
        if hparams.get("condition", False):
            tab_vec = tabular_film_module(tab_vec, delta_t, nb_trait, side_idx)
        tab_pair = (tab_vec, missing)
    else:
        tab_pair = (None, None)

    preds = compute_forward(
        kinematics, tab_pair,
        pre_mask=pre_mask, models=models, hparams=hparams
    )
    logits = preds["cls"]  # (B, num_classes)

    if target_class is None:
        target_class = logits.argmax(dim=-1)   # (B,)

    # ── score scalaire → backward ──
    if logits.shape[-1] == 1:
        score = logits.squeeze(-1).sum()
    else:
        score = logits[torch.arange(B), target_class].sum()

    score.backward()

    # grad : (B, N, C, T)
    saliency = x.grad.detach().abs()              # valeur absolue du gradient

    # Moyenne sur B et N (seulement cycles valides)
    valid = count_to_valid_mask(pre_mask, N, saliency.device)  # (B, N)
    mask  = valid.unsqueeze(-1).unsqueeze(-1).float()           # (B, N, 1, 1)
    saliency_masked = (saliency * mask).sum(dim=(0, 1))         # (C, T)
    n_valid_total   = mask.sum().item()
    if n_valid_total > 0:
        saliency_masked /= n_valid_total

    saliency_np = saliency_masked.cpu().numpy()   # (C, T)
    mean_sal    = saliency_np.mean(axis=0)         # (T,)

    # ── figure ──
    n_rows = C + 1
    fig, axes = plt.subplots(n_rows, 1, figsize=(12, 2.5 * n_rows), sharex=True)

    # Canal par canal
    for ci in range(C):
        ax  = axes[ci]
        sal = saliency_np[ci]
        ax.fill_between(range(T), sal, alpha=0.4, color="crimson")
        ax.plot(sal, color="crimson", linewidth=0.8)
        lbl = CHANNEL_NAMES[ci] if ci < len(CHANNEL_NAMES) else f"Ch{ci}"
        ax.set_ylabel(lbl, fontsize=7, rotation=0, labelpad=40)
        ax.axhline(0, color="gray", linewidth=0.4)
        if ci == 0:
            cls_label = (target_class[0].item()
                         if isinstance(target_class, torch.Tensor)
                         else target_class)
            ax.set_title(
                f"Gradient Saliency — classe cible : {cls_label}", fontsize=10
            )

    # Moyenne toutes chaînes
    ax = axes[C]
    ax.fill_between(range(T), mean_sal, alpha=0.5, color="navy")
    ax.plot(mean_sal, color="navy", linewidth=1.0)
    ax.set_ylabel("Moy.\ncanaux", fontsize=7, rotation=0, labelpad=40)
    ax.set_xlabel("Timestep")

    plt.tight_layout()
    out = os.path.join(save_path, f"saliency_{tag}.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)    
    # Log résumé
    peak_t = int(mean_sal.argmax())
    if verbose:
        logging.info(f"[Saliency] Sauvegardé: {out}")
        logging.info(
            f"[Saliency] Pic de saliency : timestep {peak_t} / {T}  "
            f"(val={mean_sal[peak_t]:.4f})"
        )
    cudnn.enabled = True


# ============================================================
# 4. GATEDFUSION CYCLE ATTENTION
# ============================================================
def plot_gatedfusion_cycle_attention(models, x, pre_mask, save_path, tag="val", verbose=False):
    """
    Plot cycle-level attention weights from GatedFusion pooling layer.
    Shows which cycles are selected by the learned attention mechanism.
    
    Args:
        models   : dict des modèles (doit contenir 'cls' = GatedFusion)
        x        : (B, N, C, T) kinematics
        pre_mask : (B,) nombre de cycles valides
        save_path: dossier de sauvegarde
        tag      : suffixe pour le nom de fichier
    """
    B, N, C, T = x.shape
    
    # Check if model is GatedFusion
    cls_head = models.get("cls")
    if cls_head is None or not hasattr(cls_head, "pooling"):
        logging.info("[GatedFusion] Model does not support cycle attention extraction")
        return
    
    # Encode kinematics
    encoder = models["encoder"]
    valid_mask = (
        count_to_valid_mask(pre_mask, N, x.device)
        if pre_mask is not None
        else torch.ones(B, N, device=x.device, dtype=torch.bool)
    )
    
    encoder.eval()
    with torch.no_grad():
        encoded_cycles = encoder.encode(x, ~valid_mask)  # (B, N, d_model)
    
    # Extract cycle attention from pooling layer
    pooling = cls_head.pooling
    pooling.eval()
    with torch.no_grad():
        _, cycle_attn = pooling(
            encoded_cycles, ~valid_mask, return_attn_weights=True
        )  # (B, N)
    
    cycle_attn_np = cycle_attn.cpu().numpy()
    
    # Compute entropy to assess concentration
    entropy = -(cycle_attn_np * np.log(np.clip(cycle_attn_np, 1e-10, 1.0))).sum(axis=1).mean()
    entropy_max = float(np.log(N))
    if verbose:
        logging.info(
            f"[GatedFusion] Cycle attention entropie moyenne : {entropy:.3f} / {entropy_max:.3f} "
            f"({'quasi-uniforme' if entropy > 0.95 * entropy_max else 'concentrée'})"
        )
    
    # Plot bar charts for each sample
    n_show = min(B, 4)
    for b in range(n_show):
        n_valid = int(valid_mask[b].sum().item())
        attn = cycle_attn_np[b, :n_valid]
        
        fig, ax = plt.subplots(figsize=(max(8, n_valid * 0.6), 5))
        colors = plt.cm.viridis(attn / attn.max())
        bars = ax.bar(np.arange(n_valid), attn, color=colors, edgecolor="black", linewidth=0.5)
        
        ax.set_xlabel("Cycle", fontsize=11)
        ax.set_ylabel("Attention Weight", fontsize=11)
        ax.set_title(f"GatedFusion Cycle Attention — Sample {b} [{n_valid}/{N} valid cycles]", fontsize=12)
        ax.set_xticks(np.arange(n_valid))
        ax.set_xticklabels(np.arange(n_valid), fontsize=9)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        
        # Add value labels on bars
        for bar, val in zip(bars, attn):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        out = os.path.join(save_path, f"gatedfusion_cycle_attention_{tag}_sample{b}.png")
        fig.savefig(out, dpi=130, bbox_inches="tight")
        plt.close(fig)
        if verbose:
            logging.info(f"[GatedFusion] Sauvegardé: {out}")

def run_lstm_diagnostics(models, val_loader, dataset, hparams,
                          keys, device, save_path, n_batches=4, verbose=False):
    """
    Lance les trois diagnostics LSTM sur les premiers n_batches du val_loader
    et sauvegarde les figures dans save_path/lstm_diag/.

    Args:
        models     : dict des modèles
        val_loader : DataLoader de validation
        dataset    : SessionDataset
        hparams    : dict de configuration
        keys       : (left_keys, right_keys, base_keys)
        device     : torch.device
        save_path  : dossier du fold courant
        n_batches  : nombre de batches à utiliser (2 suffit)
    """
    diag_path = os.path.join(save_path, "lstm_diag")
    os.makedirs(diag_path, exist_ok=True)
    if verbose:
        logging.info("-- LSTM Diagnostics --")

    encoder = models["encoder"]

    # Collecter quelques batches
    batches_inputs = []
    dataset.set_mode("val")
    for model in models.values():
        model.eval()

    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if i >= n_batches:
                break
            inp = prepare_newencoding_both_sides(batch, device, dataset, hparams, keys)
            session_ids = batch["pair_info"]["session_id_curr"]
            batches_inputs.append(inp)

    # ── Concaténer sur la dimension batch ──
    def _cat(key):
        tensors = [b[key] for b in batches_inputs if b[key] is not None]
        if not tensors:
            return None
        return torch.cat(tensors, dim=0)

    inputs = {k: _cat(k) for k in batches_inputs[0].keys()}

    x        = inputs["x"]        # (B_total, N, C, T)
    pre_mask = inputs["pre_mask"] # (B_total,)

    # -- 1. Temporal attention weights --
    plot_temporal_attention(
        encoder, x, pre_mask,
        save_path=diag_path, tag="val", verbose=verbose
    )

    # -- 1b. Cycle-to-cycle transformer attention --
    try:
        plot_cycle_attention(
            encoder, x, pre_mask, session_ids,
            save_path=diag_path, tag="val", n_show=4, verbose=verbose
        )
    except Exception as e:
        logging.info(f"[TransformerAttention] Erreur : {e}")

    # -- 2. Hidden states --
    try:
        plot_lstm_hidden_states(
            encoder, x,
            save_path=diag_path, tag="val",
            n_neurons=8, cycle_idx=0, verbose=verbose
        )
    except Exception as e:
        logging.info(f"[HiddenStates] Erreur : {e}")

    # -- 2b. GatedFusion cycle attention --
    try:
        plot_gatedfusion_cycle_attention(
            models, x, pre_mask,
            save_path=diag_path, tag="val", verbose=verbose
        )
    except Exception as e:
        logging.info(f"[GatedFusion] Erreur : {e}")

    # -- 3. Saliency — nécessite des gradients --
    try:
        # On recrée inputs avec requires_grad pour x
        for m in models.values():
            m.eval()
        plot_temporal_saliency(
            models, inputs, hparams,
            save_path=diag_path, tag="val",
            target_class=None, verbose=verbose   # classe prédite automatiquement
        )
    except Exception as e:
        logging.info(f"[Saliency] Erreur : {e}")
    if verbose:
        logging.info(f"-- Diagnostics LSTM sauvegardés dans {diag_path} --\n")
