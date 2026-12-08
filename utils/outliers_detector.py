import numpy as np
from sklearn.decomposition import PCA

def detect_all_spikes(X, amp_thresh=5.0, slope_ratio=0.3):
    # X : (N, C, T)
    X = np.asarray(X, dtype=float)

    # différences locales (vectorisées)
    dx_prev = X[..., 1:-1] - X[..., :-2]
    dx_next = X[..., 1:-1] - X[..., 2:]
    dx_across = X[..., 2:] - X[..., :-2]

    local_amp = 0.5 * (np.abs(dx_prev) + np.abs(dx_next))
    slope_bg = np.abs(dx_across) / 2.0

    det = np.zeros_like(X, dtype=bool)
    det[..., 1:-1] = (local_amp > amp_thresh) & (
        slope_bg < slope_ratio * local_amp
    )
    return det

def interpolation_to_correct(x, mask):
    """
    Corrige les valeurs aberrantes de x selon mask (True = spike)
    via interpolation linéaire entre points valides.
    - x : 1D array (N,C,T)
    - mask : booléen même taille que x
    Retourne une copie corrigée.
    """
    x = np.asarray(x, dtype=float)
    x_corr = x.copy()
    
    # indices valides et aberrants
    valid = ~mask
    if valid.sum() < 2:
        # pas assez de points pour interpoler
        return x_corr
    
    # interpolation linéaire sur indices valides
    t = np.arange(len(x))
    x_corr[mask] = np.interp(t[mask], t[valid], x[valid])
    
    return x_corr

def correct_all_spikes(X, detections):
    """
    Applique l'interpolation sur chaque capteur et cycle.
    X shape: (N, 11, 101)
    detections: bool (N, 11, 101)
    Retourne une copie corrigée de X.
    """
    N, C, T = X.shape
    X_corr = X.copy().astype(float)
    for i in range(N):
        for c in range(C):
            mask = detections[i, c]
            if np.any(mask):
                X_corr[i, c] = interpolation_to_correct(X[i, c], mask)
    return X_corr

def detect_outliers_series(X, n_components=0.95, distance_threshold=3.5, min_cycles=5,
                           truncation_threshold=5.0, min_zero_run=10):
    """
    Détection en deux passes :
    1. Artefacts de troncature (zéros consécutifs anormaux)
    2. Outliers globaux via PCA + MAD (avec vote majoritaire inter-joints)
    """
    X = np.asarray(X)
    n_cycles, T = X.shape
    if n_cycles < min_cycles:
        return np.array([], dtype=int)

    # ── Passe 1 : détection de troncature ─────────────────────────────────
    # Un cycle est tronqué si une longue plage de valeurs est anormalement
    # proche de zéro alors que la médiane ne l'est pas
    median_curve = np.median(X, axis=0)
    truncated = []
    for i, cycle in enumerate(X):
        # Résidu par rapport à la médiane
        residual = np.abs(cycle - median_curve)
        mad_curve = np.median(np.abs(X - median_curve), axis=0)
        mad_curve[mad_curve == 0] = 1e-6
        z = residual / mad_curve
        # Chercher des runs de z élevé consécutifs (= déviation soudaine prolongée)
        high_dev = z > truncation_threshold
        # Détecter les runs consécutifs
        runs = np.diff(np.concatenate([[0], high_dev.astype(int), [0]]))
        run_starts = np.where(runs == 1)[0]
        run_ends   = np.where(runs == -1)[0]
        run_lengths = run_ends - run_starts
        if np.any(run_lengths >= min_zero_run):
            truncated.append(i)

    # ── Passe 2 : PCA outliers (avec vote plutôt qu'union) ────────────────
    median = np.median(X, axis=0)
    mad    = np.median(np.abs(X - median), axis=0)
    mad[mad == 0] = 1e-6
    X_scaled = (X - median) / mad

    pca = PCA(n_components=n_components)
    X_pca   = pca.fit_transform(X_scaled)
    center  = np.median(X_pca, axis=0)
    distances = np.linalg.norm(X_pca - center, axis=1)

    dist_median = np.median(distances)
    dist_mad    = np.median(np.abs(distances - dist_median))
    dist_mad    = dist_mad if dist_mad > 0 else 1e-6
    z_scores    = (distances - dist_median) / dist_mad

    pca_outliers = np.where(z_scores > distance_threshold)[0]

    # Union des deux passes
    all_outliers = np.union1d(truncated, pca_outliers)
    return all_outliers.astype(int)


from matplotlib import pyplot as plt
def plot_cycles_with_outliers(kinematics, outliers, voted_outliers=None, title="GPS Angles", 
                              sess_id=None, side=None, threshold=None):
    n_cycles = kinematics.shape[1]
    timesteps = np.arange(kinematics.shape[-1])  # suppose 101 points
    flagged_any = set(idx for joint in outliers for idx in joint)
    rejected    = set(voted_outliers) if voted_outliers is not None else flagged_any
    def get_color(i):
        if i in rejected:
            return "red"
        elif i in flagged_any:
            return "orange"
        return "#90CAF9"  # bleu clair
    
    fig, axes = plt.subplots(5, 3, figsize=(12, 10), sharex=True)

    data_map = [
        (kinematics[0], "PelvisAnglesX", axes[0, 0]),
        (kinematics[1], "HipAnglesX", axes[1, 0]),
        (kinematics[2], "KneeAnglesX", axes[2,0]),
        (kinematics[3], "AnkleAnglesX", axes[3,0]),
        (kinematics[4], "PelvisAnglesY", axes[0, 1]),
        (kinematics[5], "HipAnglesY", axes[1, 1]),
        (kinematics[6], "PelvisAnglesZ", axes[0, 2]),
        (kinematics[7], "HipAnglesZ", axes[1, 2]),
        (kinematics[8], "FootAnglesZ", axes[4, 2]),
    ]
    for joint_idx, (data, label, ax) in enumerate(data_map):

        median_curve = np.median(data, axis=0)

        for i in range(n_cycles):
            c = get_color(i)
            ax.plot(timesteps, data[i], color=c, alpha=0.8)
            #if i in outliers[joint_idx]:
            #    ax.plot(timesteps, data[i], color="red", alpha=0.8)
            #elif any(i in outliers[k] for k in range(len(outliers)) if k != joint_idx):
            #    ax.plot(timesteps, data[i], color="orange", alpha=0.8)
            #else:
            #    ax.plot(timesteps, data[i], color="lightblue", alpha=0.6)

        ax.plot(timesteps, median_curve, color="black", linewidth=2)
        ax.set_title(label)
        ax.grid(True)
    axes[4, 0].set_xlabel("Cycle %")
    axes[4, 1].set_xlabel("Cycle %")
    axes[4, 2].set_xlabel("Cycle %")
    fig.suptitle(title)
    plt.tight_layout()
    #plt.savefig(f"dataset/outliers/{sess_id}_{side}_{str(threshold)}.jpg")
    #plt.close()
    plt.show()

def detect_outliers_joint_deviation(
    session_kin: np.ndarray,
    deviation_threshold: float = 2.5,
    min_cycles: int = 5,
    min_scale_ratio: float = 0.15,
) -> tuple:

    n_cycles, n_joints, T = session_kin.shape
    if n_cycles < min_cycles:
        return np.array([], dtype=int), np.array([], dtype=float)

    amplitudes = session_kin.max(axis=2) - session_kin.min(axis=2)
    median_amp = np.median(amplitudes, axis=0)
    scale      = np.maximum(median_amp * min_scale_ratio, 1e-6)
    kin_norm   = session_kin / scale[None, :, None]
    kin_flat   = kin_norm.reshape(n_cycles, -1)

    diff_matrix = kin_flat[:, None, :] - kin_flat[None, :, :]
    dist_matrix = np.sqrt(np.mean(diff_matrix ** 2, axis=2))  # (N, N)
    np.fill_diagonal(dist_matrix, np.nan)

    # ── Identifier le groupe central (50% cycles les plus "groupés") ──────
    mean_dist_to_all = np.nanmean(dist_matrix, axis=1)         # (N,)
    n_core    = max(int(n_cycles * 0.5), min_cycles - 1)
    core_idx  = np.argsort(mean_dist_to_all)[:n_core]          # indices du noyau

    # ── Score = distance moyenne au groupe central uniquement ─────────────
    scores = np.nanmean(dist_matrix[:, core_idx], axis=1)      # (N,)

    # ── Seuil IQR sur les scores du groupe central (stable) ───────────────
    core_scores = scores[core_idx]
    q25, q75    = np.percentile(core_scores, [25, 75])
    iqr         = max(q75 - q25, 1e-6)
    threshold   = q75 + deviation_threshold * iqr

    return np.where(scores > threshold)[0].astype(int), scores