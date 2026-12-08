import torch
from utils.constants import SIDES
import numpy as np
from utils.plot_utils import plot_bars
from xAI.plot_utils import *
import shap
import warnings
warnings.filterwarnings(
    "ignore",
    message=r"unrecognized nn\.Module: .*"
)
from tqdm import tqdm
from GPSPrediction.models.models import Wrapper
import matplotlib.pyplot as plt
import pandas as pd
import os
def count_to_valid_mask(counts, N, device) -> torch.Tensor:
    """Convert a tensor of sequence lengths to a boolean valid-position mask of shape (B, N)."""
    return torch.arange(N, device=device).unsqueeze(0) < counts.long().unsqueeze(1)

class TabularWrapper(torch.nn.Module):
    def __init__(
        self,
        tab_encoder,
        cls_head,
        encoded_cycles,
        valid_mask,
        tabular_film_module=None,
        delta_t_enc=None,
        nb_traitement=None,
        side_idx=None,
        condition=True
    ):
        super().__init__()
        self.tab_encoder = tab_encoder
        self.cls_head = cls_head
        self.encoded_cycles = encoded_cycles
        self.cycle_mask = valid_mask

        self.tabular_film_module = tabular_film_module
        self.delta_t_enc = delta_t_enc
        self.nb_traitement = nb_traitement
        self.side_idx = side_idx
        self.condition = condition

    def forward(self, tabular):
        B = tabular.shape[0]

        tab_emb, tab_mask = self.tab_encoder(tabular)

        if self.condition and self.tabular_film_module is not None:
            delta_t = self.delta_t_enc.expand(B).squeeze(-1)
            nb_trait = self.nb_traitement.expand(B).squeeze(-1)
            side = self.side_idx.expand(B)
            tab_emb = self.tabular_film_module(
                tab_emb, delta_t, nb_trait, side
            )

        # ===== cycles handling (inchangé) =====
        if self.encoded_cycles.dim() == 3:
            enc_cycles = self.encoded_cycles.expand(B, -1, -1)
            N = self.encoded_cycles.shape[1]
        else:
            enc_cycles = self.encoded_cycles.unsqueeze(0).expand(B, -1, -1)
            N = self.encoded_cycles.shape[0]

        if self.cycle_mask.dim() == 2 and self.cycle_mask.shape[1] == N:
            cyc_mask = self.cycle_mask.expand(B, -1)
        elif self.cycle_mask.dim() == 1:
            cyc_mask = self.cycle_mask.unsqueeze(0).expand(B, -1)
        else:
            cyc_mask = torch.ones(B, N, device=tabular.device)
        return self.cls_head(enc_cycles, cyc_mask, tab_emb, tab_mask)


class KinematicsWrapper(torch.nn.Module):
    """Wrapper for kinematics SHAP analysis in delta GPS pipeline."""
    def __init__(self, encoder, cls_head, tab_encoder, tabular_fixed, 
                 delta_t_enc_fixed, nb_traitement_fixed, side_idx_fixed,
                 film_condition=None):
        super().__init__()
        self.encoder = encoder
        self.cls_head = cls_head
        self.tab_encoder = tab_encoder
        self.film_condition = film_condition
        
        # Register buffers pour auto device sync
        self.register_buffer('tabular_fixed', tabular_fixed)
        self.register_buffer('delta_t_enc_fixed', delta_t_enc_fixed)
        self.register_buffer('nb_traitement_fixed', nb_traitement_fixed)
        self.register_buffer('side_idx_fixed', side_idx_fixed)
    
    def forward(self, kinematics):
        """
        Args:
            kinematics: (B, N, C, T) raw kinematics
        Returns:
            Classification logits (B, num_classes)
        """
        device = next(self.encoder.parameters()).device
        kinematics = kinematics.to(device)
        
        B = kinematics.shape[0]
        
        # Create dummy masks (all valid)
        N = kinematics.shape[1]
        valid_mask = torch.ones(B, N, dtype=torch.bool, device=device)
        
        # Encode kinematics
        encoded = self.encoder.encode(kinematics, ~valid_mask)
        
        # Expand fixed inputs to batch size (déjà sur le bon device via register_buffer)
        tab_emb, tab_mask = self.tab_encoder(self.tabular_fixed.expand(B, -1))
        delta_t_enc = self.delta_t_enc_fixed.expand(B).squeeze(-1)
        nb_traitement = self.nb_traitement_fixed.expand(B).squeeze(-1)
        side_idx = self.side_idx_fixed.expand(B)
        
        # FiLM conditioning if available
        if self.film_condition is not None:
            encoded = self.film_condition(encoded, delta_t_enc, nb_traitement, side_idx)
        
        # Classification head
        cls_out = self.cls_head(encoded, valid_mask, tab_emb, tab_mask)
        return cls_out
    
def count_to_valid_mask(counts, N, device) -> torch.Tensor:
    """Convert a tensor of sequence lengths to a boolean valid-position mask of shape (B, N)."""
    return torch.arange(N, device=device).unsqueeze(0) < counts.long().unsqueeze(1)

def shap_tabular_analysis(
    tab_train, tab_val,
    models,
    encoded_cycles, cycle_mask,
    keys,
    nb_values,
    save_path,
    delta_t_enc,
    nb_traitement,
    side_idx,
    hparams,
    batch_size=64,
    side_name="left",
    name_suffix="",
    sample_indices=None,
):
    device = next(models["encoder"].parameters()).device if isinstance(models.get("encoder"), torch.nn.Module) else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    nb_values = min(nb_values, len(tab_train))
    idx_train = np.random.choice(len(tab_train), size=nb_values, replace=False)
    background_tab = torch.tensor(tab_train[idx_train], dtype=torch.float).to(device)
    
    # prepare to_explain as torch on GPU
    explain_data = tab_val
    if sample_indices is not None:
        explain_data = np.asarray(tab_val)[list(sample_indices)]
    to_explain_tab = torch.tensor(explain_data, dtype=torch.float).to(device)
    valid_mask = count_to_valid_mask(cycle_mask, encoded_cycles.shape[1], device=encoded_cycles.device)
    Wrapped = TabularWrapper(
                            tab_encoder=models["tab_encoder"],
                            cls_head=models["cls"],
                            encoded_cycles=encoded_cycles,
                            valid_mask=valid_mask,
                            tabular_film_module=models["tabular_film_module"],
                            delta_t_enc=delta_t_enc,
                            nb_traitement=nb_traitement,
                            side_idx=side_idx,
                            condition=True
                        )
    Wrapped.to(device)
    Wrapped.eval()
    if hparams["tabular_data"] ==2:
        feature_names = keys[0] + keys[1] + keys[2] #left, right, base
    elif hparams["tabular_data"] ==1 and side_name=="left":
        feature_names = keys[0] + keys[2]
    elif hparams["tabular_data"] ==1 and side_name=="right":
        feature_names = keys[1] + keys[2]
    shap_batches = []
    data_batches = []
    e = shap.DeepExplainer(Wrapped, background_tab)
    #e = shap.Explainer(Wrapped, background_tab)
    for i in tqdm(range(0, to_explain_tab.shape[0], batch_size)):
        batch_tab = to_explain_tab[i:i+batch_size]
        shaps = e.shap_values(batch_tab, check_additivity=False)
        data_batches.append(
        batch_tab.detach().cpu().numpy() if torch.is_tensor(batch_tab) else batch_tab
    )
        if isinstance(shaps, list):
            shaps = shaps[0]
        shap_batches.append(shaps)
        if i % (batch_size * 4) == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()
    shap_values = np.concatenate(shap_batches, axis=0).squeeze(-1)
    data_values = np.concatenate(data_batches, axis=0)
    base_val = e.expected_value
    if isinstance(base_val, (list, np.ndarray)):
        base_val = np.asarray(base_val).reshape(-1)[0]

    assert len(feature_names) == shap_values.shape[1], \
        f"{len(feature_names)} noms vs {shap_values.shape[1]} features"

    explanation = shap.Explanation(
        values=shap_values,
        base_values=np.full(shap_values.shape[0], base_val),
        data=data_values,
        feature_names=feature_names
    )
            
    suffix = f"_{name_suffix}" if name_suffix else ""
    shap.plots.bar(explanation, max_display=20, show=False)
    plt.gcf().savefig(f"{save_path}/shap_native_tabular_importance_{side_name}{suffix}.jpg", bbox_inches="tight")
    plt.close()
    shap.plots.beeswarm(explanation, max_display=20, show=False)
    plt.gcf().savefig(f"{save_path}/bee_swarm_{side_name}{suffix}.jpg", bbox_inches="tight")
    plt.close()
    # Handle multiclass SHAP outputs
   
    if shap_values.ndim == 3:
        if shap_values.shape[2] == len(feature_names):
            shap_values = shap_values.mean(axis=1)
        elif shap_values.shape[1] == len(feature_names):
            shap_values = shap_values.mean(axis=2)
        else:
            shap_values = shap_values.reshape(shap_values.shape[0], -1)

    signed_importance = shap_values.mean(axis=0)
    if signed_importance.ndim != 1:
        signed_importance = signed_importance.mean(axis=tuple(range(1, signed_importance.ndim)))

    # Valeur absolue pour le tri et la hauteur
    feature_importance = np.abs(signed_importance)
    ranked_idx = np.argsort(feature_importance)[::-1]
    ranked_idx = np.asarray(ranked_idx).flatten()
    feature_names = list(feature_names)

    total_features = max(len(feature_names), 1)
    rank_values = np.empty(total_features, dtype=int)
    rank_values[ranked_idx] = np.arange(1, total_features + 1)
    top_percent = (rank_values / total_features) * 100.0

    # Save to CSV
    import pandas as pd
    df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importance,
        'rank': rank_values,
        'top_percent': top_percent,
    })
    df = df.sort_values(['importance', 'rank'], ascending=[False, True])
    df.to_csv(f"{save_path}/tabular_feature_importance_{side_name}{suffix}.csv", index=False)
    
    return feature_importance

def shap_kinematics_analysis(kin_train, kin_val, models, tabular_fixed,
                              delta_t_enc_fixed, nb_traitement_fixed, side_idx_fixed,
                              nb_values, save_path, batch_size=32, side="left",
                              name_suffix="", sample_indices=None):
    """
    SHAP analysis for kinematics data in delta GPS pipeline.
    
    Args:
        kin_train: (N_train, T, C, seq_len) training kinematics
        kin_val: (N_val, T, C, seq_len) validation kinematics
        pre_mask_train: (N_train, T) training mask
        pre_mask_val: (N_val, T) validation mask
        models: dict with 'encoder', 'cls', 'tab_encoder', 'film_condition'
        tabular_fixed: (1, D_tab) fixed tabular features
        delta_t_enc_fixed: (1, D_delta_t) fixed delta_t encoding
        nb_traitement_fixed: (1, D_traitement) fixed traitement encoding
        side_idx_fixed: (1,) fixed side index
        nb_values: number of background samples
        save_path: output directory
        batch_size: batch size for SHAP computation
        side: "left" or "right" for naming
    """
    import torch.backends.cudnn as cudnn

    cudnn_enabled = cudnn.enabled
    cudnn.enabled = False

    device = next(models["encoder"].parameters()).device

    # Models → train mode
    for model in models.values():
        if isinstance(model, torch.nn.Module):
            model.train()

    kin_bg, kin_to_explain = _prepare_shap_data(
        kin_train, kin_val, nb_values, device, sample_indices=sample_indices
    )

    wrapper = _build_wrapper(
        models, tabular_fixed, delta_t_enc_fixed,
        nb_traitement_fixed, side_idx_fixed, device
    )

    shap_values = _compute_shap(
        wrapper, kin_bg, kin_to_explain, batch_size
    )

    shap_ct, channel_importance, time_importance = _compute_importances(shap_values)

    # Plots
    _plot_time_importance(time_importance, save_path, side, name_suffix=name_suffix)
    _plot_channel_importance(channel_importance, save_path, side, name_suffix=name_suffix)
    _plot_heatmap(shap_ct, save_path, side, name_suffix=name_suffix)

    # Save CSV
    #_save_csvs(time_importance, channel_importance, shap_ct, save_path, side)

    cudnn.enabled = True

    return {
        "time_importance": time_importance,
        "channel_importance": channel_importance,
        "heatmap": shap_ct,
    }


def _prepare_shap_data(kin_train, kin_val, nb_values, device, sample_indices=None):
    nb_values = min(nb_values, len(kin_train))
    idx_train = np.random.choice(len(kin_train), size=nb_values, replace=False)
    kin_bg = kin_train[idx_train][:100].detach().clone().to(device)
    kin_to_explain = kin_val.detach().clone().to(device)
    if sample_indices is not None:
        kin_to_explain = kin_to_explain[list(sample_indices)]

    return kin_bg, kin_to_explain

def _build_wrapper(models, tabular_fixed, delta_t_enc_fixed,
                   nb_traitement_fixed, side_idx_fixed, device):
    
    wrapper = KinematicsWrapper(
        models["encoder"], models["cls"], models["tab_encoder"],
        tabular_fixed,
        delta_t_enc_fixed, nb_traitement_fixed,
        side_idx_fixed,
        film_condition=models["film_condition"]
    )
    wrapper.to(device)
    wrapper.train()
    return wrapper

def _compute_shap(wrapper, kin_bg, kin_to_explain, batch_size):
    shap_batches = []
    explainer = shap.DeepExplainer(wrapper, kin_bg)
    for i in tqdm(range(0, len(kin_to_explain), batch_size)):
        batch = kin_to_explain[i:i+batch_size]
        shaps = explainer.shap_values(batch, check_additivity=False)
        if isinstance(shaps, list):
            shaps = shaps[0]
        shap_batches.append(shaps)
        if i % (batch_size * 4) == 0:
            torch.cuda.empty_cache()
    shap_values = np.concatenate(shap_batches, axis=0)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    return np.squeeze(shap_values)








def _compute_importances(shap_values):
    if shap_values.ndim == 4:
        shap_ct = np.abs(shap_values).mean(axis=(0, 1))
    elif shap_values.ndim == 3:
        shap_ct = np.abs(shap_values).mean(axis=0)
    else:
        raise ValueError(f"Unexpected SHAP shape: {shap_values.shape}")

    channel_importance = shap_ct.mean(axis=1)
    time_importance = shap_ct.mean(axis=0)

    return shap_ct, channel_importance, time_importance

def _plot_time_importance(time_importance, save_path, side, name_suffix=""):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(time_importance, marker="o", linewidth=2)
    ax.set_title(f"Kinematics Importance over Time ({side})")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Mean |SHAP Value|")
    ax.grid(alpha=0.3)

    suffix = f"_{name_suffix}" if name_suffix else ""
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f"time_importance_{side}{suffix}.jpg"), dpi=150)
    plt.close()

def _plot_channel_importance(channel_importance, save_path, side, name_suffix=""):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(np.arange(len(channel_importance)), channel_importance)
    ax.set_title(f"Kinematics Importance by Channel ({side})")
    ax.set_xlabel("Channel")
    ax.set_ylabel("Mean |SHAP Value|")

    suffix = f"_{name_suffix}" if name_suffix else ""
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f"channel_importance_{side}{suffix}.jpg"), dpi=150)
    plt.close()

def _plot_heatmap(shap_ct, save_path, side, name_suffix=""):
    fig, ax = plt.subplots(figsize=(14, 8))
    im = ax.imshow(shap_ct, aspect='auto', cmap='RdYlBu_r')

    plt.colorbar(im, ax=ax)
    ax.set_title(f"SHAP Heatmap ({side})")
    ax.set_xlabel("Time")
    ax.set_ylabel("Channel")
    suffix = f"_{name_suffix}" if name_suffix else ""

    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f"heatmap_{side}.jpg"), dpi=150)
    plt.close()

def _save_csvs(time_importance, channel_importance, shap_ct, save_path, side):
    pd.DataFrame({
        "time_step": np.arange(len(time_importance)),
        "importance": time_importance
    }).to_csv(os.path.join(save_path, f"time_{side}.csv"), index=False)

    pd.DataFrame({
        "channel": np.arange(len(channel_importance)),
        "importance": channel_importance
    }).to_csv(os.path.join(save_path, f"channel_{side}.csv"), index=False)

    heatmap_df = pd.DataFrame(shap_ct)
    heatmap_df.to_csv(os.path.join(save_path, f"heatmap_{side}.csv"))

def shap_analysis(X_train, X_val, x_ref, model, nb_values, save_path, batch_size=64, sides_val=None, sides_train=None, X_val_raw=None, side=None):
    # nb_values = number of background samples to use
    nb_values = min(nb_values,len(X_train))
    idx_train = np.random.choice(len(X_train), size=nb_values, replace=False)
    background_X = torch.tensor(X_train[idx_train], dtype=torch.float).to("cuda:0")
    background_sides = torch.tensor([SIDES[s] for s in sides_train[idx_train]], dtype=torch.float32).to("cuda:0")
    # prepare to_explain as torch on GPU
    to_explain_X = torch.tensor(X_val, dtype=torch.float).to("cuda:0")
    to_explain_sides = torch.tensor([SIDES[s] for s in sides_val], dtype=torch.float32).to("cuda:0")

    Wrapped = Wrapper(model)
    Wrapped.to("cuda:0")
    Wrapped.eval()

    shap_batches = []
    e = shap.DeepExplainer(Wrapped, [background_X,background_sides])
    for i in tqdm(range(0, to_explain_X.shape[0], batch_size)):
        batch_X = to_explain_X[i:i+batch_size]
        batch_sides = to_explain_sides[i:i+batch_size]
        shaps = e.shap_values([batch_X, batch_sides], check_additivity=False)
        if isinstance(shaps, list):
            shaps = shaps[0]
        shap_batches.append(shaps)
        if i % (batch_size * 4) == 0:
            torch.cuda.empty_cache()
    shap_values = np.concatenate(shap_batches, axis=0) #.squeeze()

    abs_shap = np.abs(shap_values.squeeze())
    if (abs_shap.ndim ==2): 
        abs_shap = abs_shap[np.newaxis, :]
    per_sample_time = shap_values.mean(axis=1)
    channel_importance = shap_values.mean(axis=(0,2)).reshape(-1)
    channel_importance_mean = shap_values.mean(axis=2).squeeze()
    plot_bars(channel_importance, 
              title="Mean Channel importance", 
              xlabel="Channel", 
              ylabel="Importance",
              save_path=f"{save_path}/shap_channel_importance_{side}.jpg"
              )
    plot_channel_importance_boxplot(channel_importance_mean, 
                                    title="Channel Importance Distribution",
                                    xlabel="Channel", 
                                    ylabel="Importance", 
                                    save_path=f"{save_path}/shap_channel_importance_boxplot_{side}.jpg"
                                    )

    plot_time_importance_stat(per_sample_time.squeeze(), 
                              title="Time Importance (mean ± std)", 
                              xlabel="Time step", 
                              ylabel="Importance", 
                              save_path=f"{save_path}/SHAP_time_importance_stat_{side}.jpg"
                              )
    mean_abs_shap = shap_values.squeeze() + shap_values.squeeze().min() # abs_shap.mean(axis=0)
    plot_all_colored_lines(np.arange(101), X_val_raw, mean_abs_shap, x_ref, save_path=f"{save_path}/shap_curves_{X_val.shape[0]}_{side}.jpg")