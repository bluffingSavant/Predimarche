from matplotlib import cm
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from utils.joint_utils import JOINT, GPS_LEFT_ANGLES
import numpy as np
def set_labels(title, xlabel, ylabel, legend_fontsize=20):
    plt.xlabel(xlabel, fontsize=legend_fontsize)
    plt.ylabel(ylabel, fontsize=legend_fontsize)
    plt.title(title, fontsize=legend_fontsize)

def plot_importance_heatmaps(x, delta_pred, delta_true, save_path=None):
    """
    x: (B,9,101)
    delta_pred, delta_true: (B,9,101)
    """
    x = x.mean(axis=0).cpu().numpy()
    dp = delta_pred.mean(axis=0).abs().cpu().numpy()
    dt = delta_true.mean(axis=0).abs().cpu().numpy()
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    fig.suptitle(f"Mean over patients — Importance par perturbation")
    im = axes[0].imshow(dp, aspect='auto', cmap='hot', interpolation='nearest',
                    extent=[0, x.shape[1], 0, 1])
    axes[0].set_title(f"Courbe delta_pred")
    axes[0].set_yticks([])
    # même chose pour Δ vraie
    fig.suptitle(f"Mean over patients — Importance réelle (Δ true)")
    im = axes[1].imshow(dt, aspect='auto', cmap='hot', interpolation='nearest',
                    extent=[0, x.shape[1], 0, 1])
    axes[1].set_title(f"Courbe delta_true")
    axes[1].set_xlabel("% du cycle")
    axes[1].set_yticks([])
    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    fig.colorbar(im, cax=cbar_ax, label="|Δ|")
    if save_path is not None:
        plt.savefig(str(save_path))
        plt.close()
    else:
        plt.show()
        
def plot_curve_with_importance(x, x_ref, imp_pred, imp_true, save_path=None):
    """
    x: (9,101)
    imp_pred, imp_true: (9,101)
    """
    t = np.arange(x.shape[1])
    fig, axs = plt.subplots(3, 3, figsize=(18, 18))
    axs = axs.ravel()

    twin_axes = []

    for i in range(9):
        axs[i].set_ylabel('joint angle', fontsize=16)
        axs[i].plot(t, x[i], label='signal patient', color='red')
        axs[i].plot(t, x_ref[i], label='signal de reference', color='blue')

        ax2 = axs[i].twinx()
        ax2.set_ylabel('Δ value', fontsize=16)
        ax2.fill_between(t, 0, imp_pred[i],
                         color='orange', alpha=0.4, label='|Δ prédite|')
        ax2.fill_between(t, 0, imp_true[i],
                         color='blue', alpha=0.3, label='|Δ vraie|')

        twin_axes.append(ax2)
    handles = []
    labels = []

    for ax in list(axs) + twin_axes:
        h, l = ax.get_legend_handles_labels()
        for handle, label in zip(h, l):
            if label not in labels:  # évite les doublons
                handles.append(handle)
                labels.append(label)
    fig.legend(handles, labels,
            loc='center right',
            bbox_to_anchor=(1.02, 0.5),
            fontsize=16)

    plt.tight_layout(rect=[0, 0, 0.88, 1])

    if save_path is not None:
        plt.savefig(str(save_path))
        plt.close()
    else:
        plt.show()

def plot_colored_line(x, y, c, shap_values, ax=None, cmap='hot'):
    """
    Trace une courbe où chaque segment est colorié selon une valeur c.
    - x : array (n_points,)
    - y : array (n_points,)
    - c : array (n_points,) importance (ex: shap_values)
    """
    # Préparation des segments
    if hasattr(y, "detach"):  # si c'est un tensor torch
        y = y.detach().cpu().numpy()
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    points = np.array([x, y]).T.reshape(-1, 1, 2)     # shape (n_points,1,2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)  # (n_points-1,2,2)

    # Normalisation des couleurs
    norm = plt.Normalize(shap_values.min(), shap_values.max())
    lc = LineCollection(segments, cmap=cmap, norm=norm, linewidths=4)
    lc.set_array(np.asarray(c).ravel())
    lc.set_linewidth(2)
    line = ax.add_collection(lc)
    return line

def plot_all_colored_lines(x, y, mean_shap, x_ref, features=GPS_LEFT_ANGLES, title=None, xlabel=None, ylabel=None, save_path=None):
    """
    x: time axis: shape (n_points,)
    y: shape (n_samples, n_curves, n_points)
    mean_shap: shape (n_curves, n_points) OR (n_curves,) depending on usage
    x_ref: either (n_features, n_points) or (n_samples, n_features, n_points)
    """
    # If x_ref is per-sample, average across samples to get a single per-feature ref to plot
    x_ref_use = None
    if x_ref is None:
        x_ref_use = None
    else:
        x_ref = np.asarray(x_ref)
        if x_ref.ndim == 2:
            x_ref_use = x_ref
        elif x_ref.ndim == 3:
            # average across samples
            x_ref_use = x_ref.mean(axis=0)
        else:
            x_ref_use = None

    n_curves = y.shape[1]
    fig, axs = plt.subplots(n_curves//3, 3, figsize=(18, 18), layout="compressed")
    axs = axs.ravel()
    
    for i in range(n_curves):
        y_mean = y[:, i].mean(axis=0)
        plot_colored_line(x, y_mean, mean_shap[i], mean_shap, ax=axs[i])
        if x_ref_use is not None:
            axs[i].plot(x_ref_use[i], color="white", linestyle='--', linewidth=2)
        axs[i].set_facecolor((0.5, 0.5, 0.5))
        joint_name = (
            JOINT(features[i]).name
            .replace("Angles", " ")
            .replace("L", "Left ")
            .replace("R", "Right ")
            .replace("X", " X")
            .replace("Y", " Y")
            .replace("Z", " Z")
        )
        if "FootProgress" in joint_name:
            joint_name = (joint_name.replace("FootProgress", "Foot"))
        axs[i].set_title(f"{joint_name}", fontsize=30)
        #axs[i].set_ylabel(JOINT(features[i]).name, fontsize=30)
    fig.colorbar(cm.ScalarMappable(cmap='hot'), ax=axs, orientation="vertical", label="Normalized Importance", location="right", shrink=0.6)
    #set_labels(title, xlabel, ylabel)
    if save_path is not None:
        fig.canvas.draw()
        fig.savefig(str(save_path))
        plt.close()
    else:
        plt.show()

def plot_channel_importance_boxplot(importance_matrix, features=GPS_LEFT_ANGLES, title=None, xlabel=None, ylabel=None, save_path=None):
    """
    Plot the distribution of channel importance values across N cases using a boxplot.
    - importance_matrix: shape (N_cases, n_channels)
    """
    plt.figure(figsize=(10, 6))
    plt.boxplot(importance_matrix, vert=True, patch_artist=True)
    set_labels(title, xlabel, ylabel)
    plt.xticks(np.arange(1, importance_matrix.shape[1]+1), [JOINT(i).name for i in features], rotation=45, ha='right')
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(str(save_path))
        plt.close()
    else:
        plt.show()

def plot_time_importance_boxplot(importance_matrix, title=None, xlabel=None, ylabel=None, save_path=None):
    """
    Plot the distribution of time importance values across N cases using a boxplot.
    - importance_matrix: shape (N_cases, n_timesteps)
    """
    plt.figure(figsize=(12, 6))
    plt.boxplot(importance_matrix, vert=True, patch_artist=True)
    set_labels(title, xlabel, ylabel)
    plt.xticks(np.arange(1, importance_matrix.shape[1]+1, 10), [str(i) for i in range(0, importance_matrix.shape[1], 10)])
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(str(save_path))
        plt.close()
    else:
        plt.show()

def plot_time_importance_stat(importance_matrix, title=None, xlabel=None, ylabel=None, save_path=None):
    """
    Plot the mean and ±1 std of time importance values across N cases as a continuous curve.
    - importance_matrix: shape (N_cases, n_timesteps)
    """
    mean_time_importance = importance_matrix.mean(axis=0)
    std_time_importance = importance_matrix.std(axis=0)
    timesteps = np.arange(importance_matrix.shape[1])

    plt.figure(figsize=(12, 6))
    plt.plot(timesteps, mean_time_importance, label="Mean time importance", color="blue")
    plt.fill_between(
        timesteps,
        mean_time_importance - std_time_importance,
        mean_time_importance + std_time_importance,
        color="blue", alpha=0.2, label="±1 std"
    )
    set_labels(title, xlabel, ylabel)
    plt.legend()
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(str(save_path))
        plt.close()
    else:
        plt.show()