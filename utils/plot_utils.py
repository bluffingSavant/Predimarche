"""
This module provides a collection of plotting utility functions for visualizing kinematic data, model predictions, losses, and analysis results in gait analysis and machine learning contexts.

It includes functions for creating histograms, bar plots, box plots, time series plots, heatmaps, and specialized visualizations such as statistical parametric mapping (SPM) for comparing predictions and targets.

Main functions:
- plot_history: Plots histograms of data distributions with optional density.
- plot_fig_with_colorbar: Plots arrays with colorbars.
- plot_bars: Simple bar plots.

- plot_curve: Simple curve plots.
- plot_curve_with_ref: Plots curves with reference overlays.

- plot_mean_std_seq2seq: Plots mean and std for sequence-to-sequence predictions.
- plot_prediction: Plots before/after/prediction for patients.
- plot_prediction_seq2seq: Plots predictions vs true values for sequences.

- plot_loss: Plots training and validation loss curves.
- plot_subloss: Plots sub-losses.

- visualize_cycle: Visualizes a single kinematic cycle.
- visualize_session: Visualizes a session of kinematic cycles.

- plot_results: Plots delta GPS results for patients.
- plot_reference_comparison: Compares estimated references with ground truth.
- plot_spm: Performs and plots statistical parametric mapping tests.

- plot_rmse_per_patient: Bar plots of RMSE per patient.
- plot_rmse_per_patient_per_channel: Bar plots of RMSE per patient per channel.

Usage:
    Import the desired plotting functions and provide the required data arrays, labels, and optional save paths to generate visualizations.

Dependencies:
    - Matplotlib for creating plots
    - NumPy for array operations
    - SPM1D for statistical parametric mapping
    - Custom utils.joint_utils for joint names and indices
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from utils.joint_utils import *
import torch

def set_labels(title, xlabel, ylabel, legend_fontsize=20):
    plt.xlabel(xlabel, fontsize=legend_fontsize)
    plt.ylabel(ylabel, fontsize=legend_fontsize)
    plt.title(title, fontsize=legend_fontsize)


def plot_history(array, nb_bars=20, density=False, title=None, xlabel=None, ylabel=None, save_path=None):
    plt.hist(array, bins=nb_bars, density=density, edgecolor='black')
    set_labels(title, xlabel, ylabel)
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(str(save_path))
        plt.close()
    else:
        plt.show()

def plot_fig_with_colorbar(array, title=None, colorbar_label=None, xlabel=None, ylabel=None, save_path=None):
    plt.figure(figsize=(12, 6))
    plt.imshow(array, aspect="auto", cmap='hot')
    plt.colorbar(label=colorbar_label)
    set_labels(title, xlabel, ylabel)
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(str(save_path))
        plt.close()
    else:
        plt.show()

def plot_bars(array, title=None, xlabel=None, ylabel=None, save_path=None):
    plt.figure(figsize=(8, 5))
    plt.bar(range(len(array)), array)
    set_labels(title,xlabel,ylabel)
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(str(save_path))
        plt.close()
    else:
        plt.show()

def plot_curve(array, title=None, xlabel=None, ylabel=None, save_path=None):
    plt.figure(figsize=(12,5))
    set_labels(title, xlabel, ylabel)
    plt.plot(array, marker="o")
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(str(save_path))
        plt.close()
    else:
        plt.show()

def plot_multicurves(data, title=None, xlabel=None, ylabel=None, save_path=None, channel_names=None):
    """
    Plot 11 curves with custom layout:
    [1 1 1
     1 1 1
     1 1 1
     1 0 0
     0 0 1]
    
    Args:
        data: array of shape (11, T) or (T, 11)
        title: plot title
        xlabel: x-axis label
        ylabel: y-axis label
        save_path: path to save the figure
        channel_names: optional list of 11 channel names
    """
    # Ensure data is (11, T)
    if data.shape[0] != 11:
        data = data.T
    
    fig, axes = plt.subplots(5, 3, figsize=(20, 30))
    
    # Define which subplots to use based on layout
    plot_indices = [
        (0, 0), (0, 1), (0, 2),
        (1, 0), (1, 1), (1, 2),
        (2, 0), (2, 1), (2, 2),
        (3, 0), 
        (4, 2)
    ]
    
    if channel_names is None:
        channel_names = [f"Channel {i+1}" for i in range(11)]
    
    for i, (row, col) in enumerate(plot_indices):
        ax = axes[row, col]
        ax.plot(data[i], marker="o", linewidth=2)
        ax.set_title(channel_names[i], fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_ylabel(ylabel if ylabel else "Value", fontsize=10)
    
    # Hide unused subplots
    unused_indices = [(3,1), (3, 2), (4, 0), (4, 1)]
    for row, col in unused_indices:
        axes[row, col].axis('off')
    
    if xlabel:
        fig.text(0.5, 0.02, xlabel, ha='center', fontsize=12)
    
    if title:
        fig.suptitle(title, fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path is not None:
        plt.savefig(str(save_path))
        plt.close()
    else:
        plt.show()

def plot_mean_std_seq2seq(x, mask, y_true, y_pred, post_mask, stddev, mean,
                          save_folder, patient_id, epoch,
                          title="Mean ± STD (Prediction vs True)",
                          features=LEFT_ANGLES, x_ref=None):
    """
    Affiche la moyenne et l'écart-type (±1σ) des séquences vraies et prédites.

    The mean/std are computed over the valid cycles only (using `mask` for x and
    `post_mask` for y_true / y_pred). The function is robust to several mask formats:
      - an integer (number of valid cycles)
      - a 1D boolean / 0-1 array/tensor of length equal to the cycles axis
      - a longer/shorter mask: we then interpret it as a count if appropriate
    """
    x = x * stddev + mean
    y_true = y_true * stddev + mean
    y_pred = y_pred * stddev + mean

    n_features_x = x.shape[1]
    n_features_y = y_true.shape[1]
    n_features_pred = y_pred.shape[1]

    # ---- Mapping des features ----
    def make_feature_map(n_features, features):
        if n_features == len(features):
            return {f: i for i, f in enumerate(features)}
        else:
            return {i: i for i in range(n_features)}

    feature_map_x = make_feature_map(n_features_x, features)
    feature_map_y = make_feature_map(n_features_y, features)
    feature_map_pred = make_feature_map(n_features_pred, features)

    # ---- Helper to obtain valid cycle indices for a target length ----
    def valid_indices(mask_like, target_len):
        # mask_like can be: int, torch tensor, numpy array, list
        if isinstance(mask_like, int):
            cnt = max(0, min(mask_like, target_len))
            return np.arange(cnt, dtype=int)

        # convert tensors to numpy
        if torch.is_tensor(mask_like):
            arr = mask_like.detach().cpu().numpy().ravel()
        else:
            arr = np.asarray(mask_like).ravel()

        if arr.size == target_len:
            # boolean or 0/1 mask
            try:
                bool_idx = arr.astype(bool)
                return np.nonzero(bool_idx)[0].astype(int)
            except Exception:
                return np.arange(target_len, dtype=int)

        # if arr looks like counts (shorter) try interpreting as count
        cnt = int(np.round(arr.sum())) if arr.size > 0 else 0
        if 0 < cnt <= target_len:
            return np.arange(cnt, dtype=int)

        # fallback: use all cycles available
        return np.arange(target_len, dtype=int)

    # ---- Setup figure ----
    selected_indices = features
    n_display = len(selected_indices)
    n_rows = (n_display + 2) // 3
    fig, axes = plt.subplots(n_rows, 3, figsize=(15, 15))
    axes = axes.flatten()

    # determine valid indices for x (before) and y (after)
    valid_x_idx = valid_indices(mask, x.shape[0]) if x is not None else np.array([], dtype=int)
    valid_y_idx = valid_indices(post_mask, y_true.shape[0])

    t = np.arange(y_true.shape[-1])

    for k, global_idx in enumerate(selected_indices):
        local_x = feature_map_x.get(global_idx, None)
        local_y = feature_map_y.get(global_idx, None)
        local_pred = feature_map_pred.get(global_idx, None)

        mean_x = None
        # Tracer les cycles d’entrée (gris clair) and mean over valid x cycles
        if local_x is not None and valid_x_idx.size > 0:
            try:
                # x: (N, n_features_x, T)
                mean_x = x[valid_x_idx, local_x].mean(dim=0).cpu()
            except Exception:
                # fallback if numpy arrays
                mean_x = np.mean(x[valid_x_idx, local_x], axis=0)

        if mean_x is not None:
            axes[k].plot(t, mean_x, color='orange', label='M0 mean')

        # Plot individual true cycles (only valid ones)
        if local_y is not None and valid_y_idx.size > 0:
            for idx in valid_y_idx:
                cycle = y_true[idx]
                # safe guard channel exists
                if local_y < cycle.shape[0]:
                    axes[k].plot(cycle[local_y].cpu() if torch.is_tensor(cycle) else cycle[local_y],
                                 alpha=0.3, color="gray")

        # Moyenne et écart-type sur toutes les séquences valides
        if local_y is not None and valid_y_idx.size > 0:
            try:
                sel_true = y_true[valid_y_idx, local_y]  # (n_valid, T)
                mean_true = sel_true.mean(dim=0).cpu()
                std_true = sel_true.std(dim=0).cpu()
            except Exception:
                arr = np.asarray(y_true)[valid_y_idx, local_y]
                mean_true = np.mean(arr, axis=0)
                std_true = np.std(arr, axis=0)
        else:
            mean_true = std_true = None

        if local_pred is not None and valid_y_idx.size > 0:
            try:
                sel_pred = y_pred[valid_y_idx, local_pred]
                mean_pred = sel_pred.mean(dim=0).cpu()
                std_pred = sel_pred.std(dim=0).cpu()
            except Exception:
                arr = np.asarray(y_pred)[valid_y_idx, local_pred]
                mean_pred = np.mean(arr, axis=0)
                std_pred = np.std(arr, axis=0)
        else:
            mean_pred = std_pred = None

        # Courbe + ruban vrai
        if mean_true is not None:
            axes[k].plot(t, mean_true, color='blue', label='True mean')
            axes[k].fill_between(t, mean_true - std_true, mean_true + std_true,
                                 color='blue', alpha=0.2)

        # Courbe + ruban prédite
        if mean_pred is not None:
            axes[k].plot(t, mean_pred, color='red', label='Pred mean')
            axes[k].fill_between(t, mean_pred - std_pred, mean_pred + std_pred,
                                 color='red', alpha=0.2)
        if x_ref is not None:
            xr = np.asarray(x_ref)
            if xr.ndim == 2:
                axes[k].plot(t, xr[k], color='green', label='Reference')
            elif xr.ndim == 3:
                # average across samples
                axes[k].plot(t, xr.mean(axis=0)[k], color='green', label='Reference')

        # Nom d’articulation lisible
        joint_name = (
            JOINT(global_idx).name
            .replace("Angles", " ")
            .replace("L", "Left ")
            .replace("X", " X")
            .replace("Y", " Y")
            .replace("Z", " Z")
        )
        axes[k].set_title(f"{joint_name} (°)", fontsize=15)

    # ---- Nettoyage figure ----
    for ax in axes[len(selected_indices):]:
        ax.axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='center right', borderaxespad=1.0, fontsize='x-large')
    plt.suptitle(title, fontsize='x-large')
    plt.tight_layout(rect=[0, 0, 0.9, 0.95])

    # ---- Sauvegarde ----
    os.makedirs(save_folder+"/"+patient_id, exist_ok=True)
    save_path = f"{save_folder}/{patient_id}/meanstd_{epoch}.png"
    plt.savefig(str(save_path))
    plt.close()

def plot_prediction_seq2seq(y_true, y_pred, stddev, mean,
                            save_folder, patient_id, epoch, title, post_mask,
                            features=LEFT_ANGLES, nb_to_display=3, x_input=None,
                            input_mask=None, conditioning_text=None):
    """
    x_input : (N, n_features_x, T), the valid input cycles for this sample
    y_true, y_pred : (M, n_features_y, T)
    features : indices globaux à afficher (dans 0–14)
    """
    # ---- Inverse normalisation ----
    if stddev is not None:
        y_true = y_true * stddev + mean
        y_pred = y_pred * stddev + mean
        if x_input is not None:
            x_input = x_input * stddev + mean
    n_features_y = y_true.shape[1]
    n_features_pred = y_pred.shape[1]
    n_features_x = x_input.shape[1] if x_input is not None else 0

    if n_features_x == len(features):
        feature_map_x = {f: i for i, f in enumerate(features)}
    else:
        feature_map_x = {i: i for i in range(n_features_x)}

    if n_features_y == len(features):
        feature_map_y = {f: i for i, f in enumerate(features)}
    else:
        feature_map_y = {i: i for i in range(n_features_y)}

    if n_features_pred == len(features):
        feature_map_pred = {f: i for i, f in enumerate(features)}
    else:
        feature_map_pred = {i: i for i in range(n_features_pred)}

    if x_input is None:
        valid_input_indices = []
    elif input_mask is None:
        valid_input_indices = list(range(x_input.shape[0]))
    else:
        mask_array = (
            input_mask.detach().cpu().numpy()
            if torch.is_tensor(input_mask) else np.asarray(input_mask)
        ).reshape(-1)
        if mask_array.size != x_input.shape[0]:
            raise ValueError("Input-cycle mask length must match the input sequence.")
        valid_input_indices = np.flatnonzero(mask_array.astype(bool)).tolist()

    # ---- Préparation de l’affichage ----
    selected_indices = features
    n_display = len(selected_indices)
    n_rows = (n_display + 2) // 3
    fig, axes = plt.subplots(n_rows, 3, figsize=(15, 15))
    axes = axes.flatten()

    #colors = ["blue", "green", "red", "orange", "purple"]
    handles, labels = [], []

    # ---- Tracé ----
    if type(post_mask) is not int:
        length = post_mask.sum().item()
    else:
        length = post_mask
    if length <= 0:
        raise ValueError("Prediction plot requires at least one valid target cycle.")
    for k, global_idx in enumerate(selected_indices):
        local_x = feature_map_x.get(global_idx, None)
        local_y = feature_map_y.get(global_idx, None)
        local_pred = feature_map_pred.get(global_idx, None)

        if local_x is not None:
            for input_index in valid_input_indices:
                line_input, = axes[k].plot(
                    x_input[input_index, local_x],
                    alpha=0.3,
                    color="purple",
                    linestyle=":",
                    label="Input cycles" if k == 0 and input_index == valid_input_indices[0] else None,
                )
                if k == 0 and input_index == valid_input_indices[0]:
                    handles.append(line_input)
                    labels.append("Input cycles")
        if local_y is not None:
            for cycle in y_true[:length]:
                axes[k].plot(cycle[local_y], alpha=0.5, color="gray")
        # Tracer les vraies valeurs et les prédictions
        indices = np.random.choice(length, min(nb_to_display, length), replace=False)
        colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
        for j_idx, j in enumerate(indices):
            color = colors[j_idx % len(colors)]
            line_true = line_pred = None
            if local_y is not None:
                line_true, = axes[k].plot(y_true[j, local_y], linestyle="--", color=color)
            if local_pred is not None:
                line_pred, = axes[k].plot(y_pred[j, local_pred], color=color)
            if k == 0:
                if line_true is not None:
                    handles.append(line_true)
                    labels.append(f"True_{j}")
                if line_pred is not None:
                    handles.append(line_pred)
                    labels.append(f"Pred_{j}")

        # Titre clair
        joint_name = (
            JOINT(global_idx).name
            .replace("Angles", " ")
            .replace("R", "Right ")
            .replace("L", "Left ")
            .replace("X", " X")
            .replace("Y", " Y")
            .replace("Z", " Z")
        )
        axes[k].set_title(f"{joint_name} (°)", fontsize=10)

    # Supprimer les cases vides
    for ax in axes[len(selected_indices):]:
        ax.axis("off")

    fig.legend(handles, labels, loc='center right', borderaxespad=1.0, fontsize='x-large')
    plt.suptitle(title, fontsize='x-large')
    if conditioning_text:
        fig.text(0.02, 0.01, conditioning_text, fontsize=8, va="bottom", wrap=True)
    plt.tight_layout(rect=[0, 0.07 if conditioning_text else 0, 0.9, 0.95])

    os.makedirs(save_folder+"/"+patient_id, exist_ok=True)
    save_path = f"{save_folder}/{patient_id}/{epoch}.png"
    plt.savefig(str(save_path))
    plt.close()

def plot_prediction(before, after, pred, n_features=3, patient_id=None, save_folder="plots", epoch=0):
    """
    before : (N_before, C, T)
    after  : (C, T)
    pred   : (C, T)
    """
    pred = pred.T
    after = after.T
    before = np.swapaxes(before,2,1)
    C, T = after.shape
    time = range(T)
    
    fig, axes = plt.subplots(4, 3, figsize=(15,15), sharex=True)
    if n_features == 1:
        axes = [axes]

    for i in range(n_features):
        ax = axes[i//3,i%3]

        # cycles avant : on peut tracer la moyenne +/- variation
        mean_before = before[:, i, :].mean(axis=0)
        std_before  = before[:, i, :].std(axis=0)
        ax.plot(time, mean_before, color="blue", label="Avant (moy)")
        ax.fill_between(time, mean_before-std_before, mean_before+std_before, color="blue", alpha=0.2)

        # vrai cycle après
        ax.plot(time, after[i], color="green", label="Après (vrai)")

        # prédiction
        ax.plot(time, pred[i], color="red", label="Prédiction")

        ax.set_ylabel(f"Feature {i}")
        ax.legend()

    if patient_id is not None:
        fig.suptitle(f"Patient {patient_id}")

    plt.xlabel("Temps (points du cycle)")
    plt.tight_layout()
    # Save plot to folder
    os.makedirs(save_folder, exist_ok=True)
    save_path = save_folder / f"patient{patient_id}epoch{epoch}.png"
    plt.savefig(str(save_path))
    plt.close()

def plot_prediction_all_cycles(before, after, pred, n_features=3, patient_id=None, save_folder="plots", epoch=0):
    """
    before : (N_before, T, C)
    after  : (T, C)
    pred   : (T, C)
    """
    pred = pred.T
    after = after.T
    before = np.swapaxes(before,2,1)
    C, T = after.shape
    time = range(T)
    
    fig, axes = plt.subplots(4, 3, figsize=(15,15), sharex=True)
    if n_features == 1:
        axes = [axes]

    for i in range(n_features):
        ax = axes[i//3,i%3]

        # tracer chaque cycle avant
        for cycle in before[:, i, :]:
            ax.plot(time, cycle, color="gray", alpha=0.4)

        # vrai cycle après
        ax.plot(time, after[i], color="green", linewidth=2, label="Après (vrai)")

        # prédiction
        ax.plot(time, pred[i], color="red", linewidth=2, label="Prédiction")

        ax.set_ylabel(f"Feature {i}")
        ax.legend()

    if patient_id is not None:
        fig.suptitle(f"Patient {patient_id}")

    plt.xlabel("Temps (points du cycle)")
    plt.tight_layout()
    # Save plot to folder
    os.makedirs(save_folder, exist_ok=True)
    save_path = save_folder / f"all_patient{patient_id}epoch{epoch}.png"
    plt.savefig(str(save_path))
    plt.close()

def plot_loss(train_losses, val_losses, save_path, fold=0):
    plt.figure(figsize=(8,5))
    plt.plot(train_losses, label="train")
    plt.plot(val_losses, label="val")
    plt.tight_layout()
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.title("Courbes d'apprentissage")
    plt.savefig(f"{save_path}/loss_{fold}.jpg")
    plt.close()

def plot_subloss(losses, save_path):
    plt.figure(figsize=(8,5))
    for k,v in losses.items():
        plt.plot(v, label=k)
    plt.tight_layout()
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(f"{save_path}/subloss.jpg")
    plt.close()

def visualize_cycle(cycle, n_features=9, sample_id=None):
    C, T = cycle.shape
    time = range(T)
    if n_features==None:
        n_features= cycle.shape[0]
    fig, axes = plt.subplots(n_features//3, 3, figsize=(8, 3*n_features), sharex=True)
    if n_features == 1:
        axes = [axes]
    
    for i in range(n_features):
        ax = axes[i//3,i%3]
        ax.plot(time, cycle[i], linewidth=2)

    if sample_id is not None:
        fig.suptitle(f"Exemple {sample_id}")

    plt.xlabel("Temps (points du cycle)")
    plt.tight_layout()
    plt.show()

def visualize_session(
    session, features=LEFT_ANGLES, sample_id=None, hole_in_index=True,
    std=None, mean=None, x_ref=None, save_path=None,
    label_fontsize=24, tick_fontsize=20, legend_fontsize=18,
):
    N, C, T = session.shape
    time = range(T)
    rows = int(np.ceil(len(features)/3))
    fig, axes = plt.subplots(rows, 3, figsize=(18, 5*rows), sharex=True)
    if len(features) == 1:
        axes = [axes]
    if std is not None:
        session = session * std + mean
    for i in range(len(features)):
        if(hole_in_index):
            idx = features[i]
        else:
            idx = i
        ax = axes[idx//3, idx%3]
        # tracer tous les cycles avant
        for j,cycle in enumerate(session[:, idx, :]):
            ax.plot(time, cycle)
        if x_ref is not None:
            ax.plot(time, x_ref[idx], c="black", linestyle="--", linewidth=2, label="ref")
        ax.set_ylabel(JOINT(features[i]).name, fontsize=label_fontsize)
        ax.tick_params(axis="both", labelsize=tick_fontsize)
        if x_ref is not None:
            ax.legend(fontsize=legend_fontsize)

    #if sample_id is not None:
    #    fig.suptitle(f"Exemple {sample_id}", fontsize=label_fontsize + 3)

    fig.supxlabel("% of gait cycle", fontsize=label_fontsize)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97) if sample_id is not None else (0, 0.03, 1, 1))
    if save_path is not None:
        fig.savefig(f"{save_path}/session_{sample_id}.png", dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def visualize_sample(before, after, n_features=3, sample_id=None):
    """
    before : (N_before, C, T)
    after  : (C, T)
    """

    #before = before.permute(0,2,1)
    #after = after.T
    C, T = after.shape
    time = range(T)

    fig, axes = plt.subplots(n_features, 1, figsize=(8, 3*n_features), sharex=True)
    if n_features == 1:
        axes = [axes]

    for i in range(n_features):
        ax = axes[i]
        # tracer tous les cycles avant
        for cycle in before[:, i, :]:
            ax.plot(time, cycle, color="gray", alpha=0.4)

        # tracer le cycle après
        ax.plot(time, after[i], color="green", linewidth=2, label="Après")

        ax.set_ylabel(f"Feature {i}")
        ax.legend()

    if sample_id is not None:
        fig.suptitle(f"Exemple {sample_id}")

    plt.xlabel("Temps (points du cycle)")
    plt.tight_layout()
    plt.show()

def classer(gps):
        if gps <= -1.6:
            return "Amélioration"
        elif gps >= 1.6:
            return "Aggravation"
        else:
            return "Stabilité"

def plot_results(df_origin, save_folder, hparams):
    mean_errors = df_origin.groupby(["pid", "side"])["error_deltaGPS"].mean().sort_values()
    std_errors = df_origin.groupby(["pid", "side"])["error_deltaGPS"].std()
    low, high = float(hparams["low"]), float(hparams["high"])
    best_pairs = list(mean_errors.head(2).index)
    worst_pairs = list(mean_errors.tail(2).index)
    selected_pairs = best_pairs + worst_pairs

    seen = set()
    selected_pairs = [p for p in selected_pairs if not (p in seen or seen.add(p))]

    for pid, side in selected_pairs:
        df = df_origin[(df_origin["pid"] == pid) & (df_origin["side"] == side)].copy()
        if df.empty:
            continue

        df["Categorie_pred"] = df["deltaGPS_pred"].apply(classer)
        df["Categorie_gt"] = df["deltaGPS_true"].apply(classer)

        higher_bound = max(df["deltaGPS_pred"].max(), df["deltaGPS_true"].max())
        lower_bound = min(df["deltaGPS_pred"].min(), df["deltaGPS_true"].min())

        # Couleurs par catégorie
        couleurs = {"Amélioration": "green", "Aggravation": "red", "Stabilité": "orange"}

        # Zones colorées
        ymin = min(lower_bound - 1, -4)
        ymax = max(higher_bound + 1, 4)
        plt.axhspan(ymin, low, facecolor="green", alpha=0.2)
        plt.axhspan(low, high, facecolor="white", alpha=0.2)
        plt.axhspan(high, ymax, facecolor="red", alpha=0.2)

        # Scatter plot
        for cat, data in df.groupby("Categorie_pred"):
            plt.scatter(data['cycle'], data['deltaGPS_pred'], marker='x', color=couleurs.get(cat, "k"))
        for cat, data in df.groupby("Categorie_gt"):
            plt.scatter(data['cycle'], data['deltaGPS_true'], marker='o', color=couleurs.get(cat, "k"))
        mean_pred = df['deltaGPS_pred'].mean()
        mean_gt = df['deltaGPS_true'].mean()
        plt.axhline(mean_pred, label="Mean Pred", linestyle="--", color="red")
        plt.axhline(mean_gt, label="Mean GT", linestyle="--", color="blue")

        # Légende
        legend_elements = [
            Line2D([0], [0], marker='.', color='b', label='Mean GT'),
            Line2D([0], [0], marker='.', color='r', label='Mean Pred'),
            Line2D([0], [0], marker='o', color='w', label='Ground Truth',
                markerfacecolor='black', markersize=5),
            Line2D([0], [0], marker='x', color='w', label='Prediction',
                markeredgecolor='black', markersize=5)
        ]
        try:
            mean_val = mean_errors.loc[(pid, side)]
            std_val = std_errors.loc[(pid, side)]
        except Exception:
            mean_val = df["error_deltaGPS"].mean()
            std_val = df["error_deltaGPS"].std()

        plt.xlabel("Cycle")
        plt.ylabel("DeltaGPS")
        plt.title(f"PID: {pid} | {side} | mean error = {mean_val:.2f} ± {std_val:.2f}")
        plt.legend(handles=legend_elements, loc="best")
        os.makedirs(save_folder, exist_ok=True)
        plt.savefig(f"{save_folder}/deltaGPS_{pid}_{side}.png")
        plt.close()

def plot_curve_with_ref(x, x_ref, channels, title=None, xlabel=None, ylabel=None, save_path=None):
    _, axes = plt.subplots(1, 1, figsize=(15, 12), sharex=True)
    colors = ["blue", "green", "red"]
    for j, channel in enumerate(channels):
        axes.plot(x[-1, channel], color=colors[j], label=JOINT(channel).name)
        axes.plot(x_ref[channel], color=colors[j], linestyle='--')
    axes.legend()
    set_labels(title,xlabel,ylabel)
    if save_path is not None:
        plt.savefig(str(save_path))
        plt.close()
    else:
        plt.show()

def plot_reference_comparison(true_ref, est_ref, est_gt=None, X_val=None, n_features=3, joints_idx=None, save_path=None):
    """
    Affiche la référence estimée vs vraie référence pour quelques features.
    true_ref, est_ref: arrays (C, T)
    n_features: nombre de features à afficher
    """
    C, T = true_ref.shape
    t = np.arange(T)
    n_features = min(n_features, C)
    fig, axes = plt.subplots(3, 3, figsize=(15,15), sharex=True)
    if n_features == 1:
        axes = np.array([[axes]])

    for i in range(n_features):
        ax = axes[i//3, i%3]
        ax.plot(t, true_ref[i], label="Ground Truth ref", color="blue", linewidth=2)
        ax.plot(t, est_ref[i], label="With predicted GPS ref", linestyle="--", color="red")
        if est_gt is not None:
            ax.plot(t, est_gt[i], label="with GT GPS ref", linestyle="--", color="green")
        if X_val is not None:
            ax.plot(t, X_val[i], label="Children with CP mean", linestyle="--", color="black")
        ax.set_ylabel(f"{JOINT(joints_idx[i]).name}")

    plt.xlabel(f"% of cycle")
    ax_list = np.array(axes).ravel()
    handles, labels = [], []
    for ax in ax_list:
        h, l = ax.get_legend_handles_labels()
        if h:
            handles, labels = h, l
            break
    if handles:
        fig.legend(handles, labels, loc='center right', bbox_to_anchor=(1.02, 0.5), fontsize='medium')
        plt.tight_layout(rect=[0, 0, 0.88, 1])
    else:
        plt.tight_layout()

    if save_path is not None:
        plt.savefig(str(save_path))
        plt.close()
    else:
        plt.show()


import spm1d
def plot_spm(all_preds, all_targets, all_sides, refs, save_folder=None):

    def plot_spm_one_side(preds, targets, side, ref, save_folder=None):
        # --- Ensure shape (N, 101, nb_vars)
        if preds.shape[-2] != 101:
            preds = np.transpose(preds, (0, 2, 1))
            targets = np.transpose(targets, (0, 2, 1))

        # ======================
        # Hotelling T2
        # ======================
        t2 = spm1d.stats.hotellings_paired(preds, targets)
        t2_inference = t2.inference(0.05)

        t2_inference.plot()
        plt.title(f"SPM Hotelling T² - Side {side}")
        plt.xlabel("Gait cycle (%)")

        if save_folder is not None:
            plt.savefig(f"{save_folder}/t2_inference_{side}.jpg")
            plt.close()
        else:
            plt.show()

        # ======================
        # Univariate SPM
        # ======================
        alpha = 0.05
        nb_comparisons = preds.shape[2]
        p_critical = spm1d.util.p_critical_bonf(alpha, nb_comparisons)

        spm_results = []
        for i in range(nb_comparisons):
            Y_input = preds[:, :, i]
            Y_output = targets[:, :, i]

            t = spm1d.stats.ttest_paired(Y_input, Y_output)
            t_inf = t.inference(alpha=p_critical, two_tailed=True)
            spm_results.append(t_inf)

        # ======================
        # Plot
        # ======================
        fig, axs = plt.subplots(5, 3, figsize=(25, 15))

        ylim_values = np.array([
            [0, 30], [-10, 10], [-20, 20],
            [-20, 60], [-15, 15], [-10, 40],
            [-15, 70], [-10, 30], [-50, 0],
            [-30, 30],
            [-30, 20]
        ])

        plot_index = np.array([
            [0, 1, 2],
            [3, 4, 5],
            [6, 7, 8],
            [9, -1, -1],
            [-1, -1, 10]
        ])
        for i, ax in zip(plot_index.flat, axs.flat):
            if i == -1:
                ax.set_axis_off()
                continue

            input_mean = preds[:, :, i].mean(axis=0)
            output_mean = targets[:, :, i].mean(axis=0)
            input_std = preds[:, :, i].std(axis=0)
            output_std = targets[:, :, i].std(axis=0)
            ax.plot(ref[i], label="Reference", linestyle="--",linewidth=2, color="black")
            ax.plot(input_mean, label="Prediction", linewidth=2)
            ax.fill_between(
                range(101),
                input_mean - input_std,
                input_mean + input_std,
                alpha=0.5
            )

            ax.plot(output_mean, label="Target", linewidth=2)
            ax.fill_between(
                range(101),
                output_mean - output_std,
                output_mean + output_std,
                alpha=0.5
            )

            ax.set_title(f"{ANGLE_NAMES_11[i]} ({side})", fontsize=8)
            ax.set_xlabel("Gait cycle (%)", fontsize=6)
            ax.set_ylabel("Angle (°)", fontsize=6)
            ax.set_ylim(ylim_values[i])
            ax.grid(True)
            ax.tick_params(axis="both", labelsize=6)

            bottom, top = ax.get_ylim()

            if spm_results[i].h0reject:
                for cl in spm_results[i].clusters:
                    x0, x1 = cl.endpoints
                    ax.axvspan(x0, x1, color="black", alpha=0.3)
                    ax.text(
                        (x0 + x1) / 2,
                        top - 0.8 * (top - bottom),
                        f"p<{np.ceil(cl.P*1000)/1000}",
                        ha="center",
                        fontsize=6
                    )

        handles, labels = axs[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower left", fontsize=10)

        plt.suptitle(f"SPM results - Side {side}", fontsize=14)
        plt.subplots_adjust(left=0.05, bottom=0.05, right=0.98, top=0.93, wspace=0.2, hspace=0.6)

        if save_folder is not None:
            plt.savefig(f"{save_folder}/spm_plots_{side}.jpg")
            plt.close()
        else:
            plt.show()

    # ======================
    # Split by side
    # ======================
    all_sides = np.asarray(all_sides)

    for side in ["L", "R"]:
        mask = all_sides == side
        if np.sum(mask) == 0:
            print(f"No data for side {side}, skipping.")
            continue

        plot_spm_one_side(
            all_preds[mask],
            all_targets[mask],
            side,
            refs[side],
            save_folder
        )




def plot_rmse_per_patient(rmse_per_patient,save_folder=None):
    """
    rmse_per_patient : dict {pid : rmse_value}
    """
    pids = list(rmse_per_patient.keys())
    for side in ["L", "R"]:
        rmses = [np.mean(rmse_per_patient[pid][side]) for pid in pids]

        plt.figure(figsize=(12,5))
        plt.bar(range(len(pids)), rmses)
        plt.xticks(range(len(pids)), pids, rotation=90)
        plt.ylabel("RMSE")
        plt.title("RMSE par patient")
        plt.tight_layout()
        if save_folder is not None:
            plt.savefig(str(save_folder)+f"/rmse_patient_{side}.jpg")
            plt.close()
        else:
            plt.show()

def plot_rmse_per_patient_per_channel(rmse_per_patient_per_channel, channel_names=None,save_folder=None):
    """
    rmse_per_patient_per_channel : dict {pid : array/list of shape (11,)}
        Exemple : rmse_per_patient_per_channel[101] = [RMSE_c1, RMSE_c2, ..., RMSE_c11]

    channel_names : optional list of channel labels (len=11)
    """
    patient_ids = list(rmse_per_patient_per_channel.keys())
    patient_ids_sorted = sorted(patient_ids)

    for side in ["L", "R"]:
        rmse_matrix = np.array([rmse_per_patient_per_channel[pid][side] for pid in patient_ids_sorted])
        # rmse_matrix[p, c] = RMSE du patient p, channel c
        num_patients = len(patient_ids_sorted)
        num_channels = rmse_matrix.shape[1]

        if channel_names is None:
            channel_names = [f"Channel {i+1}" for i in range(num_channels)]

        # 11 subplots arrangés automatiquement
        rows = 4
        cols = 3
        fig, axes = plt.subplots(rows, cols, figsize=(16, 12))
        axes = axes.flatten()

        for c in range(num_channels):
            axes[c].bar(range(num_patients), rmse_matrix[:, c])
            axes[c].set_title(channel_names[c])
            axes[c].set_xticks(range(num_patients))
            axes[c].set_xticklabels(patient_ids_sorted, rotation=90, fontsize=8)
            axes[c].set_ylabel("RMSE")

        # Masquer les subplots inutilisés
        for i in range(num_channels, rows * cols):
            axes[i].axis("off")

        plt.suptitle("RMSE par patient pour chaque channel", fontsize=16)
        plt.tight_layout()
        if save_folder is not None:
            plt.savefig(str(save_folder)+f"/rmse_patient_channel_{side}.jpg")
            plt.close()
        else:
            plt.show()