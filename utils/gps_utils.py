"""
This module provides utility functions for computing and analyzing the Gait Profile Score (GPS) and related metrics from kinematic data.

It includes functions to calculate RMSE by side and sensor, compute errors and save results, calculate GVS (Gait Variable Score) for individual cycles, aggregate GPS from GVS, and perform updated GPS computations with before/after comparisons.

There are 2 "compute_gps" functions in this file:
- compute_gps: Computes GPS for given input and reference data (unmasked input). It is used whenever GPS needs to be computed from raw data.
- compute_gps_updated: Computes GPS for outputs, targets, and befores, with aggregation by cycle, patient, and global levels. It is used mainly during evaluation to summarize results.
Main functions:
- compute_GVS: Computes GVS for each valid cycle of each patient.
- compute_single_GPS: Aggregates GPS from GVS for patients.
- compute_gps_updated: Computes GPS for outputs, targets, and befores, with aggregation by cycle, patient, and global levels.

Usage:
    Import the required functions for GPS computations in kinematic analysis scripts.

Dependencies:
    - NumPy for array operations
    - Pandas for data manipulation and CSV output
    - utils.joint_utils for angle names and GPS indices
"""
import numpy as np
from utils.joint_utils import GPS_INDICES
import pandas as pd
import torch
from pathlib import Path
CUR_DIR_PATH = Path(__file__)
ROOT = CUR_DIR_PATH.parents[1]
LEFT_REF = np.load(f"{ROOT}/data/LKinematics_Ref.npy") 
RIGHT_REF = np.load(f"{ROOT}/data/RKinematics_Ref.npy")

def compute_gvs(x, x_ref):
    diff = x - x_ref.unsqueeze(0) if x.dim() == 3 else x - x_ref
    if diff.dim() == 3:
        gvs = torch.sqrt(torch.mean(diff**2, dim=-1))
    else:
        gvs = torch.sqrt(torch.mean(diff**2, dim=-1))
    return gvs

def compute_gps_from_gvs(gvs):
    # gvs: (..., 9)
    # GPS = sqrt( (1/N) * sum_i gvs_i^2 )
    return torch.sqrt(torch.mean(gvs**2, dim=-1))

def compute_gps(x, x_ref):
    assert x.shape[-1] == 101, "Input doesn't have 101 timesteps"
    #assert x.shape[-2] == 9, "Input doesn't have 9 angles"
    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x, dtype=torch.float32)
    if not isinstance(x_ref, torch.Tensor):
        x_ref = torch.tensor(x_ref, dtype=torch.float32)
    gvs = compute_gvs(x, x_ref)
    return compute_gps_from_gvs(gvs)

def compute_mgps(x, x_ref):
    """Compute modified GPS (without Hip Y)
    Source: Leaving hip rotation out of a conventional 3D gait model 
    improves discrimination of pathological gait in cerebral palsy:
    A novel neural network analysis. Barton et al. (2019)
    """
    assert x.shape[-2] == 8, "Input doesn't have 8 angles"
    return compute_gps(x, x_ref)

def compute_GVS(all_outputs, x_ref, mask):
    """
    Calcule GVS pour chaque cycle valide de chaque patient.
    
    Formule :
        GVS_i,c = sqrt( (1/T) * sum_t (x_{i,c,t} - x_ref_{c,t})^2 )
    
    Paramètres
    ----------
    all_outputs : ndarray (B, N_max, C, T)
        Batch de séries (B patients, N_max cycles max, C variables, T pas de temps).
    mask : ndarray (B,)
        Nombre de cycles valides pour chaque patient (<= N_max).
    x_ref : ndarray (C, T)
        Série de référence.
    
    Retour
    ------
    results : list[np.ndarray]
        Pour chaque patient, un tableau (N_valid, C) contenant le GVS
        des cycles valides uniquement.
    """
    all_outputs = np.array(all_outputs)
    mask = np.array(mask).astype(int)
    x_ref = np.array(x_ref)

    B, N_max, C, T = all_outputs.shape
    if x_ref.shape != (C, T):
        raise ValueError(f"x_ref doit avoir la forme {(C, T)}, mais a {x_ref.shape}")

    results = []
    for b in range(B):
        n_valid = mask[b]
        if n_valid == 0:
            results.append(np.zeros((0, C)))
            continue

        # Garder uniquement les cycles valides
        valid_cycles = all_outputs[b, :n_valid]   # (n_valid, C, T)

        # Diff par rapport à la référence
        diff = (valid_cycles - x_ref[None, :, :]) ** 2  # (n_valid, C, T)
        gvs = np.sqrt(np.mean(diff, axis=2))            # (n_valid, C)

        results.append(gvs)
    return results

def compute_single_GPS(all_gvs):
    """
    Calcule le GPS pour chaque patient à partir des GVS.

    Paramètres
    ----------
    all_gvs : list of np.ndarray
        Liste de longueur B (patients).
        Chaque élément est un tableau (N_valid, C) contenant les GVS
        pour les cycles valides d’un patient.

    Retour
    ------
    gps_per_patient : np.ndarray (B,)
        Valeurs GPS pour chaque patient.
    """
    gps_list = []
    for gvs in all_gvs:
        if gvs.shape[0] == 0:
            continue
        # sqrt(mean(GVS^2) sur les variables)
        gps_cycles = np.sqrt(np.mean(gvs**2, axis=1))  # (N_valid,)
        gps_list.append(gps_cycles)
        
    gps = np.concatenate(gps_list, axis=0)
    if(len(gps_list)==1):
        gps = np.array([gps])
    return gps

def _as_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)

def compute_gps_updated(all_outputs, all_pids, all_etiologies, all_sides, gps_before, gps_after, nb_before, nb_after, mask, dataset, side="both", ref_indices=GPS_INDICES):
    """
    Calcule le GPS pour outputs, targets et befores, avec agrégation par cycle, patient et global.
    data should be shape (B,N,T,C)
    """
    # --- Outputs ---
    all_outputs = _as_numpy(all_outputs)
    all_pids = _as_numpy(all_pids)
    all_etiologies = _as_numpy(all_etiologies)
    all_sides = _as_numpy(all_sides)
    gps_before = [_as_numpy(values).reshape(-1) for values in gps_before]
    gps_after = [_as_numpy(values).reshape(-1) for values in gps_after]
    nb_before = _as_numpy(nb_before)
    nb_after = _as_numpy(nb_after)
    mask = _as_numpy(mask)
    mean = _as_numpy(dataset.mean)
    std = _as_numpy(dataset.std)

    all_outputs = all_outputs * std[None, :] + mean[None, :]
    if(all_outputs.shape[-1]==101):
        all_outputs= all_outputs.swapaxes(2,3)
    if all_outputs.shape[-1]==11:
        indices = [0,1,2,3,4,5,6,9,10] # Go from the 11 angles to 9 angles of GPS computation
        all_outputs = all_outputs[:,:,:,indices]
    mask = mask.sum(axis=1)
    
    # --- Compute GVS with x_ref adapted per side ---
    B = all_outputs.shape[0]
    gvs_outputs_list = []
    
    for b in range(B):
        if all_sides[b] == "L":
            x_ref = LEFT_REF[:,ref_indices]
        elif all_sides[b] == "R":
            x_ref = RIGHT_REF[:,ref_indices]
        else:
            print("WRONG SIDE SELECTION. X_REF NOT INITIALISED")
            x_ref = np.concatenate((LEFT_REF, RIGHT_REF), axis=1)[:,ref_indices]
        
        # Compute GVS for this sample with appropriate reference
        gvs = compute_GVS(all_outputs[b:b+1], x_ref, mask[b:b+1])
        gvs_outputs_list.append(gvs[0])
    
    gps_outputs = compute_single_GPS(gvs_outputs_list) # (N,)

    gps_after = np.hstack([arr for arr in gps_after])
    rmse_cycles =  np.sqrt((gps_outputs - gps_after) ** 2)

    gps_before = np.hstack([arr for arr in gps_before])
    gps_split = np.split(gps_before, np.cumsum(nb_before)[:-1])
    mean_gps_before=[]
    for gps in gps_split:
        mean_gps_before.append(gps.mean())

    all_pids = np.repeat(all_pids, nb_after)
    gps_before = np.repeat(mean_gps_before, nb_after)
    all_sides = np.repeat(all_sides, nb_after)
    all_etiologies = np.repeat(all_etiologies, nb_after)
    delta_gps_true = gps_after - gps_before
    delta_gps_pred = gps_outputs - gps_before
    
    results = []
    curr_pid = ""
    for i, pid in enumerate(all_pids):
        if (pid != curr_pid and curr_pid != "") or curr_pid == "":
            cycle = 0
            curr_pid = pid
        else:
            cycle+=1
        results.append({"pid": pid, "side": all_sides[i], "cycle": cycle, "etiology": all_etiologies[i],
                        "gps_target": gps_after[i], "gps_output": gps_outputs[i], "gps_before": gps_before[i],
                        "error_pred_gps": rmse_cycles[i], 
                        "deltaGPS_true": delta_gps_true[i], "deltaGPS_pred": delta_gps_pred[i], 
                        "error_deltaGPS": np.abs(delta_gps_true[i]-delta_gps_pred[i]),
                        "relative_deltaGPS": np.abs(delta_gps_true[i]-delta_gps_pred[i])/delta_gps_true[i]}
                        )

    df = pd.DataFrame(results)

    # --- Sauvegarde ---
    return df
