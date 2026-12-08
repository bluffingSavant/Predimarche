"""
template_fulldata.py
Comprehensive training pipeline for delta GPS prediction using PyTorch.
Supports K-Fold cross-validation, pretraining, multi-task learning, and flexible hyperparameter
configuration via YAML.

Usage:
    python template_fulldata.py config.yaml [--key1=value1 --key2=value2 ...]

Author: Ilias Maoudj
Date: September 2026
"""
import os
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import logging
import shutil
import csv
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from hyperpyyaml import load_hyperpyyaml
from orion.client import report_results, get_experiment

from utils.helpers import *
from utils.plot_utils import plot_loss, plot_subloss
from utils.orion_utils import parse_arguments
from utils.joint_utils import GPS_INDICES, ANGLES_INDICES
from xAI.SHAP import shap_tabular_analysis, shap_kinematics_analysis
from xAI.lstm_diagnostics import run_lstm_diagnostics
from dataset.SessionDataset import SessionDataset
from example.models.cls_head import KinematicsOnlyHead

from example.pipeline.delta_gps_pipeline import (
    # Feature type utilities
    init_tab_encoder_types,
    # Data utilities
    _pad_to_max_length, compute_class_weights, side_distribution, _freeze_encoder,
    build_optimizer, build_scheduler,
    # Encoding and forward pass
    prepare_newencoding_both_sides, compute_feats, compute_forward,
    # Loss and metrics
    compute_loss, compute_metrics,
    # Training dataset utilities
    augment_extreme_pairs, gen_newdataloaders, plot_mean_delta_distribution,
    # Validation and metrics computation
    plot_metrics, plot_aggregated_roc, plot_deltagps_preds,
    # Cross-validation splits
    setup_split_newdeltagps,
)


# ============================================================
# SETUP HELPERS
# ============================================================
def setup_logging(save_folder):
    """Configure logging to file and console."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.FileHandler(os.path.join(save_folder, "train.log")),
            logging.StreamHandler(sys.stdout),
        ],
    )


def setup_seeds(seed):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_save_folder(hparams):
    """Get or create the save folder for the current trial."""
    trial_id = os.getenv("ORION_TRIAL_ID", "unknown_trial")
    folder = os.path.join(hparams["save_path"], str(trial_id))
    os.makedirs(folder, exist_ok=True)
    return folder, trial_id


# ============================================================
# TRAIN / VAL LOOPS
# ============================================================


def train_one_epoch(models, train_loader, dataset, criterions,
                    optimizer, scheduler, device, hparams, keys, epoch, save_path=None, phase=None):
    dataset.set_mode("train")
    for model in models.values():
        model.train()

    total_loss = 0.0
    all_labels, all_logits, all_deltas, all_regressed, all_std = [], [], [], [], []
    for batch in train_loader:
        optimizer.zero_grad()

        inputs = prepare_newencoding_both_sides(batch, device, dataset, hparams, keys)
        feats = compute_feats(
            inputs["x"], models,
            hparams, hparams["augment"],
            pre_mask=inputs["pre_mask"], tabular=inputs["tabular"], 
            delta_t_enc=inputs["delta_t_enc"], side_idx=inputs["side_idx"], nb_traitement=inputs["nb_traitement"],
            mean_delta=inputs["mean_delta"],
            kin_stats={
                "left": dataset.kin_stats_left,
                "right": dataset.kin_stats_right,
            },
            features=dataset.features,
        )
        predictions = compute_forward(
            feats["kinematics"], feats["tab_vec"],
            pre_mask=inputs["pre_mask"], models=models, epoch=epoch, hparams=hparams,
            phase=phase,
            ignore_tabular=(phase == "kin_only"),
        )
        losses = compute_loss(
            predictions, inputs["labels"], criterions,
            mean_delta=inputs["mean_delta"], dataset=dataset, hparams=hparams,
        )

        losses["total"].backward()
        optimizer.step()
        
        y_reg_denorm = (predictions["reg"]["mu"].detach().cpu() 
                    * dataset.std_deltagps 
                    + dataset.mean_deltagps)
        total_loss += losses["total"].item()
        all_labels.append(inputs["labels"].detach().cpu())
        all_logits.append(predictions["cls"].detach().cpu())
        all_regressed.append(y_reg_denorm)
        all_deltas.append(inputs["mean_delta"].detach().cpu())
        all_std.append(inputs["std_delta"].detach().cpu())

    all_labels = torch.cat(all_labels)
    all_logits = torch.cat(all_logits)
    all_regressed = torch.cat(all_regressed)
    all_deltas = torch.cat(all_deltas)
    all_std = torch.cat(all_std)
    metrics = compute_metrics(all_logits, all_labels, hparams, all_deltas, all_regressed, epoch=epoch)
    
    # Plot training predictions if save_path provided
    if save_path is not None and epoch % 10 == 0 and hparams["show_progress"] and hparams["w_reg"] !=0.0 :
        all_delta = all_deltas.numpy()
        all_regressed_np = all_regressed.numpy()
        all_delta_std = all_std.numpy()
        order = np.argsort(all_delta)
        plot_deltagps_preds(
            all_delta[order], all_delta_std[order], all_regressed_np[order],
            save_path, hparams, "cls", epoch
        )
    
    return {"loss": total_loss / len(train_loader), "metrics": metrics}


@torch.no_grad()
@torch.no_grad()
def validate_one_epoch(models, val_loader, dataset, criterions,
                       device, hparams, keys, epoch, save_path, phase=None):
    dataset.set_mode("val")
    for model in models.values():
        model.eval()

    loss_accum = {"total": 0.0, **{k: 0.0 for k in criterions}}
    all_labels, all_logits, all_deltas, all_regressed, all_std = [], [], [], [], []

    for batch in val_loader:
        inputs = prepare_newencoding_both_sides(batch, device, dataset, hparams, keys)
        feats = compute_feats(
            inputs["x"], models,
            hparams, augment=False,
            pre_mask=inputs["pre_mask"], tabular=inputs["tabular"], 
            delta_t_enc=inputs["delta_t_enc"], side_idx=inputs["side_idx"], nb_traitement=inputs["nb_traitement"]
        )
        predictions = compute_forward(
            feats["kinematics"], feats["tab_vec"],
            pre_mask=inputs["pre_mask"], models=models, epoch=epoch, hparams=hparams,
            phase=phase,
            ignore_tabular=(phase == "kin_only"),
        )
        losses = compute_loss(
            predictions, inputs["labels"], criterions,
            mean_delta=inputs["mean_delta"], dataset=dataset, hparams=hparams,
        )

        for key in loss_accum:
            loss_accum[key] += losses[key].item()

        y_reg_denorm = (predictions["reg"]["mu"].detach().cpu() 
                        * dataset.std_deltagps 
                        + dataset.mean_deltagps)
        all_regressed.append(y_reg_denorm)
        all_labels.append(inputs["labels"].detach().cpu())
        all_std.append(inputs["std_delta"].detach().cpu())
        all_logits.append(predictions["cls"].detach().cpu())
        all_deltas.append(inputs["mean_delta"].detach().cpu())

    all_labels = torch.cat(all_labels)
    all_logits = torch.cat(all_logits)
    all_regressed = torch.cat(all_regressed)
    all_deltas = torch.cat(all_deltas)
    all_std = torch.cat(all_std)
    n = len(val_loader)
    avg_losses = {k: v / n for k, v in loss_accum.items()}
    
    metrics = compute_metrics(all_logits, all_labels, hparams, all_deltas, all_regressed, epoch=epoch)
    if epoch % 10 == 0 and hparams["show_progress"] and hparams["w_reg"] !=0.0:
        all_delta = all_deltas.numpy()
        all_regressed_np = all_regressed.numpy()
        all_delta_std = all_std.numpy()
        order = np.argsort(all_delta)
        plot_deltagps_preds(
            all_delta[order], all_delta_std[order], all_regressed_np[order],
            save_path, hparams, "cls", epoch
        )
    return {"losses": avg_losses, "metrics": metrics}


# ============================================================
# FOLD TRAINING
# ============================================================
def train_fold(fold, train_idx, val_idx, dataset,
               models, criterions, hparams, save_folder,
               device, keys):
    fold_folder = os.path.join(save_folder, str(fold))
    os.makedirs(fold_folder, exist_ok=True)
    logging.info(f"\n{'=' * 20} Fold {fold} {'=' * 20}")

    # — Patient / pair splits —
    train_ipps = {dataset.pairs_consecutive[i]["ipp"] for i in train_idx}
    val_ipps   = {dataset.pairs_consecutive[i]["ipp"] for i in val_idx}
    # Save the IPP lists for reproducibility and later comparison
    try:
        train_ipps_list = sorted(list(train_ipps))
        val_ipps_list = sorted(list(val_ipps))
        seed = str(hparams.get("seed", 0))
        with open(os.path.join(fold_folder, f"train_ipps_{seed}.txt"), "w", encoding="utf-8") as f:
            for ipp in train_ipps_list:
                f.write(f"{ipp}\n")
        with open(os.path.join(fold_folder, f"val_ipps_{seed}.txt"), "w", encoding="utf-8") as f:
            for ipp in val_ipps_list:
                f.write(f"{ipp}\n")
    except Exception as e:
        logging.warning(f"Could not write IPP lists for fold {fold}: {e}")
    train_pairs_all = [p for p in dataset.pairs_all if p["ipp"] in train_ipps]
    if not hparams.get("unlimited_train", False):
        train_pairs_all = [
            p for p in train_pairs_all
            if p["delta_t"] >= hparams["min"] and p["delta_t"] <= hparams["max"]
        ]
    val_pairs_filtered = [p for p in dataset.pairs_consecutive if p["ipp"] in val_ipps]
    train_pairs = train_pairs_all
    """
    if hparams["augmented_pairs"]:
        augmented_pairs = augment_extreme_pairs(
            train_pairs_all,
            dataset=dataset,
            n_augmented_low=int(hparams.get("n_augmented_low", 200)),
            n_augmented_high=int(hparams.get("n_augmented_high", 200))
        )
        train_pairs += augmented_pairs

        original_pairs_all = dataset.pairs_all          # backup
        dataset.pairs_all  = train_pairs      # temporary override
    """
    logging.info(f"  Actual train distribution (pairs_all)  : {side_distribution(train_pairs, hparams)}")
    logging.info(f"  Actual validation distribution (filtered months [{hparams['min']}-{hparams['max']}]) : {side_distribution(val_pairs_filtered, hparams)}")

    use_weighted_sampler = bool(hparams.get("use_weighted_sampler", False))
    weights = None if use_weighted_sampler else compute_class_weights(train_pairs_all, hparams)
    train_loader, val_loader = gen_newdataloaders(
        dataset, train_ipps, val_ipps,
        int(hparams["batch_size"]),
        hparams=hparams,
        use_weighted_sampler=use_weighted_sampler,
        unlimited_train=bool(hparams.get("unlimited_train", False)),
    )

    #plot_mean_delta_distribution(train_pairs, val_pairs_filtered, fold_folder, fold, hparams)

    # — Restore immediately after constructing the data loaders ────────────
    #if hparams["augmented_pairs"]:
    #    dataset.pairs_all = original_pairs_all

    if weights is not None:
        criterions["cls"].weight_ce = torch.tensor(weights, device=device)

    # — Dataset statistics (training data only, excluding augmented pairs) ─
    dataset.tabular_stats = dataset.compute_tabular_stats(train_pairs_all)
    dataset.compute_kinematics_stats(train_pairs_all)

    # — Reset model weights —
    for name, model in models.items():
        #logging.info(f"Reset trainable parameters of model {name}")
        if (((name == "tab_encoder" or "tabular_film" in name) and int(hparams["tabular_data"]) == 0)
            or ("film" in name and not hparams["condition"])):
            continue
        model.apply(reset_weights)
        if fold == 0:
            params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logging.info(f"Module {name} has {millify(params)} trainable parameters.")

    encoder_path = _resolve_encoder_path(hparams, save_folder, fold)
    if hparams.get("mode") == "pretrain":
        pretrain(
            hparams,
            models["encoder"],
            models["kin_only_cls"],
            train_loader,
            val_loader,
            dataset,
            encoder_path,
            device,
        )
        return None

    if hparams.get("mode") == "finetune":
        if not os.path.isfile(encoder_path):
            raise FileNotFoundError(f"Missing fold encoder for finetuning: {encoder_path}")
        models["encoder"].load_state_dict(torch.load(encoder_path, map_location=device))
        logging.info("Loaded pretrained encoder")

    # — Optimizer & scheduler —
    optimizer = build_optimizer(models, hparams)
    scheduler = build_scheduler(optimizer, train_loader, hparams)

    # — Training loop —
    best = {"val_loss": float("inf"), "epoch": 0, "val_acc": 0, "state": None, "rmse": float("inf")}
    train_losses, val_losses = [], []
    sub_losses = {k: [] for k in criterions}

    # two-phase training support: first train on kinematics only, then switch
    # to tabular-enabled training when the validation patience triggers.
    phase = "kin_only" if hparams.get("kin_only_then_tabular", False) else "both"
    switched = False

    for epoch in tqdm(range(1, int(hparams["n_epochs"]) + 1)):
        # keep warmup encoder unfreezing behavior for early epochs
        _freeze_encoder(models, freeze=(epoch < int(hparams["warmup_epochs"])))

        train_out = train_one_epoch(models, train_loader, dataset, criterions,
                                    optimizer, scheduler, device, hparams, keys, epoch,
                                    save_path=os.path.join(fold_folder, "train_rmse") if epoch % 10 == 0 else None,
                                    phase=phase)
        val_out   = validate_one_epoch(models, val_loader, dataset, criterions,
                                       device, hparams, keys, epoch, save_path=fold_folder,
                                       phase=phase)
        scheduler.step(val_out["losses"]["total"])
        train_losses.append(train_out["loss"])
        val_losses.append(val_out["losses"]["total"])
        for key in sub_losses:
            sub_losses[key].append(val_out["losses"].get(key, 0.0))

        log_payload = {
            "train_loss": train_out["loss"],
            "val_loss":   val_out["losses"]["total"],
            "cls_loss":   val_out["losses"].get("cls", 0.0),
            "reg_loss":   val_out["losses"].get("reg", 0.0),
        }
        early_stop, best = log_results(
            epoch, train_out["metrics"], val_out["metrics"],
            models, int(hparams["patience"]), log_payload, best, hparams,
        )
        if early_stop:
            # If configured, switch from kinematics-only to tabular phase instead
            # of stopping on the first plateau.
            if phase == "kin_only" and hparams.get("kin_only_then_tabular", False) and not switched:
                logging.info("Kinematics-only plateau reached — switching to tabular phase. Freezing encoder and enabling tabular parameters.")

                # --- Transfer compatible weights from kin_only_cls to cls ---
                # kin_only_cls learned an attention pool during the kinematics-only phase. The full
                # "cls" model was randomly reset at the beginning of the fold and was never used
                # (ignore_tabular=True bypassed it). Without this transfer, it would start from
                # scratch on its pooling layer when tabular features are introduced, losing the
                # benefit of kinematics-only pretraining.
                if "kin_only_cls" in models and "cls" in models:
                    kin_only_state = models["kin_only_cls"].state_dict()
                    cls_state = models["cls"].state_dict()
                    transferable = {
                        k: v for k, v in kin_only_state.items()
                        if k in cls_state and cls_state[k].shape == v.shape
                    }
                    skipped = set(kin_only_state.keys()) - set(transferable.keys())
                    if skipped:
                        logging.info(f"Weights from kin_only_cls not transferred to cls (missing or different shape): {skipped}")
                    if transferable:
                        cls_state.update(transferable)
                        models["cls"].load_state_dict(cls_state)
                        logging.info(f"Transferred weights from kin_only_cls -> cls: {sorted(transferable.keys())}")
                    else:
                        logging.info("No transferable weights found between kin_only_cls and cls (different names or shapes).")

                # Freeze encoder weights
                _freeze_encoder(models, freeze=True)
                # Ensure tabular modules are trainable
                for name in ("tab_encoder", "tabular_film_module"):
                    if name in models and models[name] is not None:
                        for p in models[name].parameters():
                            p.requires_grad = True
                if "kin_only_cls" in models:
                    for p in models["kin_only_cls"].parameters():
                        p.requires_grad = False
                # Rebuild optimizer and scheduler so new param groups take effect
                optimizer = build_optimizer(models, hparams, mode="finetuning")
                scheduler = build_scheduler(optimizer, train_loader, hparams)

                # Completely reset the "best" tracking: otherwise, a patience counter stored
                # in `best` by log_results would not be reset, and the early stop that just
                # triggered could fire again at the next epoch before the tabular phase had
                # any chance to train. The saved states (state_cls, etc.) from the kin_only
                # phase are no longer meaningful once the forward pass switches to the full model.
                best = {"val_loss": float("inf"), "epoch": epoch, "val_acc": 0, "state": None, "rmse": float("inf")}

                switched = True
                phase = "both"
                train_losses = []
                val_losses = []
                sub_losses = {k: [] for k in criterions}
            # otherwise stop training
            else:
                break

    # — Restore best checkpoint —
    logging.info(f"Load best state (epoch {best['epoch']})")
    for name, model in models.items():
        state = best.get(f"state_{name}")
        if state is None:
            logging.warning(f"No saved state for model {name} in best checkpoint; skipping load.")
            continue
        missing, unexpected = model.load_state_dict(state, strict=False)
        model.to(device)
        if hparams.get("save_model", False):
            path = os.path.join(fold_folder, f"model_{name}.pth")
            torch.save(model.state_dict(), path)
        model.eval()

    # — Final evaluation —
    fold_metrics = plot_metrics(
        models, val_loader=val_loader, device=device,
        best_epoch=best["epoch"], dataset=dataset,
        hparams=hparams, keys=keys, save_path=fold_folder
    )
    #plot_loss(train_losses, val_losses, fold_folder)
    #plot_subloss(sub_losses, fold_folder)
    logging.info(f"Fold {fold} (basic) "
                #f"| RMSE={best['rmse']:.4f} "
                f"| AUC={fold_metrics['auc']:.4f} "
                f"| F1={fold_metrics['metrics_base']['f1_weighted']:.4f} "
                f"| BalAcc={fold_metrics['metrics_base']['balanced_acc']:.4f}")
    logging.info(f"Fold {fold} (adjusted) "
                # f"| RMSE={best['rmse']:.4f} "
                 f"| AUC={fold_metrics['auc']:.4f} "
                 f"| F1={fold_metrics['metrics_adj']['f1_weighted']:.4f} "
                 f"| BalAcc={fold_metrics['metrics_adj']['balanced_acc']:.4f}")


    # — Accumulate F1 by (fold, seed) for multi-seed analysis —
    scores_path = os.path.join(save_folder, "fold_scores.csv")
    score_row = {
        "fold": fold,
        "seed": hparams.get("seed", 0),
        "f1_base": fold_metrics["metrics_base"]["f1_weighted"],
        "f1_adj": fold_metrics["metrics_adj"]["f1_weighted"],
        "auc": fold_metrics["auc"].item(),
        "balanced_acc_base": fold_metrics["metrics_base"]["balanced_acc"],
    }
    write_header = not os.path.isfile(scores_path)
    with open(scores_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(score_row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(score_row)
    if hparams.get("show_progress", True) and hparams.get("run_lstm_diagnostics", False):
        run_lstm_diagnostics(
            models      = models,
            val_loader  = val_loader,
            dataset     = dataset,
            hparams     = hparams,
            keys        = keys,
            device      = device,
            save_path   = fold_folder,
            n_batches   = 1,        # approximately 2*batch_size samples are enough
        )

    # — Tabular feature importance —
    feature_ranks = {}
    
    if hparams.get("compute_tabular_importance", False):
        logging.info("Computing explainability features...")
        tab_val = []
        kin_val = []
        kin_raw_val = []
        mask_val = []
        delta_t_enc_val = []
        nb_traitement_val = []
        side_idx_val = []
        
        with torch.no_grad():
            for batch in val_loader:
                inputs = prepare_newencoding_both_sides(batch, device, dataset, hparams, keys)
                feats = compute_feats(inputs['x'], models, hparams, augment=False, pre_mask=inputs['pre_mask'], tabular=inputs['tabular'], 
                                      delta_t_enc=inputs['delta_t_enc'], side_idx=inputs['side_idx'], nb_traitement=inputs['nb_traitement'])
                if inputs['tabular'] is not None:
                    tab_val.append(inputs['tabular'].cpu())
                kin_val.append(feats['kinematics'].cpu())
                kin_raw_val.append(inputs['x'].cpu())
                mask_val.append(inputs['pre_mask'].cpu())
                delta_t_enc_val.append(inputs['delta_t_enc'].cpu())
                nb_traitement_val.append(inputs['nb_traitement'].cpu())
                side_idx_val.append(inputs['side_idx'].cpu())
                
        kin_val = _pad_to_max_length(kin_val, pad_dim=1, pad_value=0)
        kin_raw_val = _pad_to_max_length(kin_raw_val, pad_dim=1, pad_value=0)
        kin_val = torch.cat(kin_val, dim=0)
        kin_raw_val = torch.cat(kin_raw_val, dim=0)
        mask_val = torch.cat(mask_val, dim=0)
        delta_t_enc_val = torch.cat(delta_t_enc_val, dim=0)
        nb_traitement_val = torch.cat(nb_traitement_val, dim=0)
        side_idx_val = torch.cat(side_idx_val, dim=0)
        
        # Use mean kin and mask as fixed
        fixed_kin = kin_val.mean(dim=0, keepdim=True).to(device)
        fixed_mask = mask_val.mean(dim=0, keepdim=True).round().bool().to(device)
        fixed_delta_t = delta_t_enc_val.mean(dim=0, keepdim=True).to(device)
        fixed_nb_traitement = nb_traitement_val.mean(dim=0, keepdim=True).to(device)
        
        # Background: random subset for explanations
        nb_bg = min(100, len(kin_raw_val))
        idx_bg = np.random.choice(len(kin_raw_val), nb_bg, replace=False)
        kin_raw_bg = kin_raw_val[idx_bg]
        fixed_tabular = None
        if tab_val:
            tab_val_tensor = torch.cat(tab_val, dim=0)
            nb_bg_tab = min(100, len(tab_val_tensor))
            idx_bg_tab = np.random.choice(len(tab_val_tensor), nb_bg_tab, replace=False)
            tab_bg = tab_val_tensor[idx_bg_tab]
            fixed_tabular = tab_val_tensor.mean(dim=0, keepdim=True).to(device)
        else:
            tab_bg = None
            fixed_tabular = None

        worst_subset_path = os.path.join(fold_folder, "worst_xai_subset.csv")
        worst_subset_df = pd.read_csv(worst_subset_path) if os.path.exists(worst_subset_path) else None
        if worst_subset_df is not None and not worst_subset_df.empty:
            subset_indices = np.asarray(worst_subset_df.index.tolist())
            subset_size = min(int(hparams.get("worst_xai_subset", 20)), len(subset_indices))
            subset_indices = subset_indices[:subset_size]
            logging.info(f"Running xAI on {subset_size} worst-case rows from {worst_subset_path}")
        else:
            subset_indices = None
            logging.info("No worst-case subset found; running xAI on the full validation set")
        
        for side_idx_val_sample, side_name in [(0, "left"), (1, "right")]:
            side_fixed = torch.tensor([side_idx_val_sample], dtype=torch.long).to(device)

            if tab_bg is not None:
                try:
                    shap_tabular_analysis(
                        tab_bg.numpy(),
                        tab_val_tensor.numpy(),
                        models,
                        fixed_kin,
                        fixed_mask,
                        keys,
                        nb_bg_tab,
                        fold_folder,
                        delta_t_enc=fixed_delta_t,
                        nb_traitement=fixed_nb_traitement,
                        side_idx=side_fixed,
                        side_name=side_name,
                        hparams=hparams,
                        name_suffix="worst_subset" if subset_indices is not None else "",
                        sample_indices=subset_indices,
                    )
                except Exception as exc:
                    logging.warning(f"Tabular SHAP failed for {side_name}: {exc}")

            try:
                shap_kinematics_analysis(
                    kin_raw_bg, kin_raw_val, models,
                    fixed_tabular if fixed_tabular is not None else torch.zeros((1, 1), device=device),
                    fixed_delta_t,
                    fixed_nb_traitement, side_fixed,
                    nb_values=nb_bg//4, save_path=fold_folder,
                    batch_size=4, side=side_name,
                    name_suffix="worst_subset" if subset_indices is not None else "",
                    sample_indices=subset_indices,
                )
            except Exception as exc:
                logging.warning(f"Kinematic SHAP failed for {side_name}: {exc}")
            
            if tab_bg is not None:
                csv_name = f"tabular_feature_importance_{side_name}_worst_subset.csv" if subset_indices is not None else f"tabular_feature_importance_{side_name}.csv"
                if os.path.exists(os.path.join(fold_folder, csv_name)):
                    df = pd.read_csv(os.path.join(fold_folder, csv_name))
                    feature_ranks = {
                        row["feature"]: float(
                            row.get("top_percent", row.get("rank_percentile", row.get("percentile", idx + 1)))
                        )
                        for idx, row in df.iterrows()
                    }
    
    
    return (
        best["rmse"],
        fold_metrics["auc"],
        fold_metrics["matrices"],
        fold_metrics["per_class"],
        fold_metrics["metrics_base"]["f1_weighted"],
        fold_metrics["metrics_base"].get("f1_per_class", np.zeros(hparams["num_classes"])),
        fold_metrics["metrics_base"]["balanced_acc"],
        fold_metrics["val_out"],
        feature_ranks,
    )

# ============================================================
# PRETRAINING
# ============================================================
# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================
def train_model(dataset, hparams: dict, save_folder: str):
    device = _setup_device()
    models, keys = _setup_models(dataset, hparams, save_folder, device)
    _setup_criterions(hparams, device)

    mode = hparams.get("mode", "scratch")
    if mode not in {"scratch", "pretrain", "finetune"}:
        raise ValueError(f"Unsupported training mode: {mode!r}. Choose scratch, pretrain, or finetune.")

    split_out    = setup_split_newdeltagps(dataset.pairs_consecutive,
                                           hparams=hparams, save_path=save_folder)
    split, _     = split_out["splits"], split_out["labels"]

    fold_results = _run_folds(split, dataset, models, hparams,
                               save_folder, device, keys)
    if mode == "pretrain":
        logging.info("Kinematics-only pretraining finished for all folds.")
        return models
    _log_summary(fold_results, hparams)

    # Plot aggregated ROC over all folds
    overall_auc = plot_aggregated_roc(fold_results["val_outs"], save_folder, hparams)
    _report_orion(fold_results, overall_auc, hparams["objective"])

    return models


# ============================================================
# HELPERS
# ============================================================

def _setup_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Device : {device}")
    return device


def _resolve_encoder_path(hparams: dict, save_folder: str, fold: int) -> str:
    """Return the per-fold pretrained encoder path."""
    configured_path = hparams.get("encoder_path")
    if not configured_path or str(configured_path).lower() in {"false", "none"}:
        return os.path.join(save_folder, f"encoder_{fold}.pth")
    configured_path = os.path.abspath(os.path.expanduser(str(configured_path)))
    if "{fold}" in configured_path:
        return configured_path.format(fold=fold)
    return os.path.join(configured_path, f"encoder_{fold}.pth")


def _setup_models(dataset, hparams, save_folder, device) -> dict:
    models = hparams["models"]
    keys = (None, None, None)
    missing_threshold = hparams.get("missing_threshold", 0.5)
    models, keys = init_tab_encoder_types(dataset, models, hparams, device, missing_threshold)
    for model in models.values():
        model.to(device)

    if (
        (hparams.get("kin_only_then_tabular", False) or hparams.get("mode") == "pretrain")
        and "cls" in models
    ):
        models["kin_only_cls"] = KinematicsOnlyHead(
            d_model=hparams["hidden_dim"],
            dropout=hparams.get("dropout", 0.2),
        ).to(device)
        logging.info("Initialized KinematicsOnlyHead for kin-only phase.")

    return models, keys


def _setup_criterions(hparams, device) -> None:
    for v in hparams["criterions"].values():
        v.to(device)


def _log_pair_stats(dataset) -> None:
    for name, pairs in [
        ("pairs_consecutive", dataset.pairs_consecutive),
        ("pairs_all",         dataset.pairs_all),
    ]:
        delta_ts = [p["delta_t"] for p in pairs]
        logging.info(f"{name}: min={min(delta_ts):.1f}, "
                     f"max={max(delta_ts):.1f}, n={len(delta_ts)}")

def _run_folds(split, dataset, models, hparams,
               save_folder, device, keys) -> dict:
    all_matrices = np.zeros((hparams["num_classes"], hparams["num_classes"]))
    fold_rmses, fold_aucs, fold_f1s, fold_bal_accs = [], [], [], []
    fold_auc_per_class, fold_f1_per_class = [], []

    fold_val_outs = []
    fold_feature_ranks = []
    for fold, (train_idx, val_idx) in enumerate(split):
        if hparams.get("mode") == "pretrain":
            train_fold(
                fold, train_idx, val_idx, dataset, models,
                hparams["criterions"], hparams, save_folder, device, keys,
            )
            continue
        rmse, auc, matrix, auc_per_class, f1_w, f1_per_class, bal_acc, val_out, feature_ranks = train_fold(
            fold, train_idx, val_idx, dataset,
            models, hparams["criterions"], hparams,
            save_folder, device, keys
        )
        all_matrices        += matrix
        fold_rmses.append(float(rmse))
        fold_aucs.append(float(auc))
        fold_f1s.append(float(f1_w))
        fold_bal_accs.append(float(bal_acc))
        fold_auc_per_class.append(auc_per_class)
        fold_f1_per_class.append(f1_per_class)
        fold_val_outs.append(val_out)
        fold_feature_ranks.append(feature_ranks)

    # Process SHAP feature ranks
    
    if hparams.get("compute_tabular_importance", False) and int(hparams["tabular_data"]) != 0:
        all_features = set()
        for ranks in fold_feature_ranks:
            all_features.update(ranks.keys())
        all_features = sorted(all_features)
        
        summary_data = []
        for feature in all_features:
            top_percent_values = [ranks.get(feature, 100.0) for ranks in fold_feature_ranks]
            avg_top_percent = np.mean(top_percent_values)
            std_top_percent = np.std(top_percent_values)
            summary_data.append({
                'feature': feature,
                'avg_rank': avg_top_percent,
                'std_rank': std_top_percent,
                'avg_top_percent': avg_top_percent,
                'std_top_percent': std_top_percent,
                **{f'fold_{i}': rank for i, rank in enumerate(top_percent_values)}
            })
        summary_df = pd.DataFrame(summary_data)
        summary_df = summary_df.sort_values('avg_top_percent')
        summary_df.to_csv(os.path.join(save_folder, "shap_feature_ranks_summary.csv"), index=False)
    
    return {
        "matrices":      all_matrices,
        "rmses":         fold_rmses,
        "aucs":          fold_aucs,
        "f1s":           fold_f1s,
        "bal_accs":      fold_bal_accs,
        "auc_per_class": np.array(fold_auc_per_class),
        "f1_per_class":  np.array(fold_f1_per_class),
        "n_folds":       len(fold_rmses),        "val_outs":      fold_val_outs,    }

def _log_summary(fold_results: dict, hparams: dict) -> None:
    n        = fold_results["n_folds"]
    rmses    = fold_results["rmses"]
    aucs     = fold_results["aucs"]
    f1s      = fold_results["f1s"]
    bal_accs = fold_results["bal_accs"]
    apc      = fold_results["auc_per_class"]
    f1pc     = fold_results["f1_per_class"]

    class_names = (["Improvement", "Stabilization", "Worsening"]
                   if hparams["num_classes"] == 3
                   else ["Improvement", "Worsening"])

    def _mean_std(arr, axis=0):
        return np.mean(arr, axis=axis), np.std(arr, axis=axis)

    # Confusion matrix
    logging.info(f"\n=== Confusion Matrix over {n} folds ===\n{fold_results['matrices']}")
    TN, FP, FN, TP = fold_results["matrices"].ravel()
    f1_score_pos = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else 0.0
    f1_score_neg = 2 * TN / (2 * TN + FP + FN) if (2 * TN + FP + FN) > 0 else 0.0
    f1_score = (f1_score_pos + f1_score_neg) / 2
    logging.info(f"F1-score (amel.) on total confusion matrix: {f1_score_neg:.4f}")
    logging.info(f"F1-score (aggrav.) on total confusion matrix: {f1_score_pos:.4f}")
    logging.info(f"F1-score (macro) on total confusion matrix: {f1_score:.4f}")
    # Global summary table
    m_auc,  s_auc  = _mean_std(aucs)
    m_f1,   s_f1   = _mean_std(f1s)
    m_ba,   s_ba   = _mean_std(bal_accs)
    m_rmse, s_rmse = _mean_std(rmses)

    logging.info(
        f"\n{'Metric':<20} {'Mean':>10} {'±':>4} {'Std':>10}\n"
        + "-" * 46 + "\n"
        + f"{'AUC':<20} {m_auc:>10.4f} {'±':>4} {s_auc:>10.4f}\n"
        + f"{'F1-score':<20} {m_f1:>10.4f} {'±':>4} {s_f1:>10.4f}\n"
        + f"{'Balanced Acc':<20} {m_ba:>10.4f} {'±':>4} {s_ba:>10.4f}\n"
    #    + f"{'RMSE':<20} {m_rmse:>10.4f} {'±':>4} {s_rmse:>10.4f}\n"
        + "-" * 46
    )

    # Per-fold details
    logging.info("\n=== Per-fold details ===")
    logging.info(f"{'Fold':<6} {'AUC':>8} {'F1':>8} {'BalAcc':>8} {'RMSE':>8}")
    for i in range(n):
        logging.info(
            f"{i:<6} {aucs[i]:>8.4f} {f1s[i]:>8.4f} "
            f"{bal_accs[i]:>8.4f} {rmses[i]:>8.4f}"
        )

    # AUC by class
    #m_apc, s_apc = _mean_std(apc)
    #logging.info("\n=== AUC by class ===")
    #for i, cls in enumerate(class_names):
    #    logging.info(f"  {cls:<15} : {m_apc[i]:.4f} ± {s_apc[i]:.4f}")

    # F1 by class
    m_f1pc, s_f1pc = _mean_std(f1pc)
    logging.info("\n=== F1 by class ===")
    for i, cls in enumerate(class_names):
        logging.info(f"  {cls:<15} : {m_f1pc[i]:.4f} ± {s_f1pc[i]:.4f}")

    # RMSE details
    #logging.info(
    #    f"\n=== RMSE ({n} folds) ===\n"
    #    + f"  Meilleur : Fold {int(np.argmin(rmses))} ({np.min(rmses):.4f})\n"
    #    + f"  Pire     : Fold {int(np.argmax(rmses))} ({np.max(rmses):.4f})"
    #)

def _report_orion(fold_results, overall_auc, objective="AUC"):
    metrics = {
        "AUC":  {"name": "AUC",  "value": round(float(overall_auc), 4)},
        "F1":   {"name": "F1",   "value": round(float(np.mean(fold_results["f1s"])), 4)},
    #    "RMSE": {"name": "RMSE", "value": round(float(np.mean(fold_results["rmses"])), 4)},
    }

    report_results([
        {
            "name":  m["name"],
            "type":  "objective" if key == objective else "statistic",
            "value": m["value"] if objective == "RMSE" or key != objective else 1-m["value"],
        }
        for key, m in metrics.items()
    ])


# ============================================================
# ENTRY POINT
# ============================================================
if __name__ == "__main__":
    file = sys.argv[1:] if len(sys.argv) > 1 else ["example/configs/config_delta_gps.yaml"]
    hparams_file, run_opts, overrides = parse_arguments(file)

    with open(hparams_file) as fin:
        hparams = load_hyperpyyaml(fin, overrides)
    for k, v in run_opts.items():
        if k in hparams:
            if v == "True": v = True
            if v == "False": v = False
            hparams[k] = v

    setup_seeds(int(hparams.get("seed", 42)))
    save_folder, trial_id = get_save_folder(hparams)
    n_completed = n_total_trials = 0
    try: # if we're on SLURM with Orion, fetch the number of completed trials for logging
        experiment = get_experiment(save_folder.split("/")[-2], version=1)
        trials = experiment.fetch_trials()
        n_total_trials = len(trials)
        n_completed = sum(t.status == "completed" for t in trials)
    except:
        pass

    setup_logging(save_folder)

    features = GPS_INDICES if hparams["C"] == 9 else ANGLES_INDICES
    exclude_near_boundary = hparams.get("exclude_near_boundary", 0)
    if isinstance(exclude_near_boundary, str):
        try:
            exclude_near_boundary = float(exclude_near_boundary)
        except ValueError:
            exclude_near_boundary = None

    dataset = SessionDataset(hparams.get("data_path", "data/npz_datasets/Updated_dataset.npz"), min=hparams["min"], max=hparams["max"], features=features,
                             filter_threshold=hparams["filter_threshold"],
                             exclude_near_boundary=exclude_near_boundary,
                             low=hparams.get("low", -1.6)
                             )
    
    dataset.tabular_stats = dataset.compute_tabular_stats(dataset.pairs_all)
    n_total, n_consec_patients, n_sessions = dataset.get_number_of_patients()
    logging.info("=" * 50)
    logging.info(f"Completed trials: {n_completed} / {n_total_trials}")
    logging.info(f"Trial ID: {trial_id}")
    logging.info(f"Patients total             : {n_total}")
    logging.info(f"Patients with consec. pairs: {n_consec_patients}")
    logging.info(f"Number of sessions: {n_sessions}")
    

    _log_pair_stats(dataset)
    overrides = overrides.replace('\n', ', ')
    shutil.copy(hparams_file, os.path.join(save_folder, "config.yaml"))
    overrides_file = open(os.path.join(save_folder, "overrides.txt"), "w")
    overrides_file.write(overrides)
    overrides_file.close()
    logging.info(f"Overrides      : {overrides}")

    train_model(dataset, hparams, save_folder)
    logging.info("Training finished.")