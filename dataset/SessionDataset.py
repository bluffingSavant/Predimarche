
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
from collections import Counter, defaultdict
from datetime import datetime
import torch
from torch.utils.data import DataLoader
from utils.outliers_detector import *
from utils.gps_utils import compute_gps, LEFT_REF, RIGHT_REF
from utils.tabular_utils import *
from utils.pipeline_config import ETIOLOGIES
from utils.plot_utils import visualize_session

class SessionDataset(torch.utils.data.Dataset):

    def __init__(self, npz_path, min=18, max=36, features=None, correct_spikes=True, patient_subset=None,
                 filter_threshold=2.5, visualize=False, exclude_near_boundary=None, low=-1.6,
                 visualize_session_ids=()):
        self.visualize = visualize
        self.visualize_session_ids = set(visualize_session_ids)  # sessions to plot before/after cycle filtering
        self.features = features
        self.patient_subset = patient_subset  # set d'IPP autorisés
        self.min = min
        self.max = max
        self.exclude_near_boundary = exclude_near_boundary
        self.low = float(low)
        self.n_total_pairs_before_filter = 0
        self.n_filtered_pairs = 0
        self._load_npz(npz_path)
        self._optional_spike_correction(correct_spikes)
        self._filter_and_reduce_gps(dist_threshold=filter_threshold)
        self._prepare_dates()
        self._prepare_start_indices()
        self._split_fields()
        self._build_ipp_index()
        self._create_pairs_and_stats()

        self.tabular_stats = {}
        self.kin_stats_left = {}
        self.kin_stats_right = {}

    # ============================================================
    # LOAD
    # ============================================================
    def _load_npz(self, path):
        npz = np.load(path, allow_pickle=False)
        self.data = {}

        for k in npz.files:
            arr = npz[k]
            if np.issubdtype(arr.dtype, np.number):
                self.data[k] = torch.from_numpy(arr)
            else:
                self.data[k] = arr

        npz.close()
        self.data_keys = set(self.data.keys())
        self.session_ids = self.data["session_id"]

    # ============================================================
    # SPIKE CORRECTION
    # ============================================================

    def _optional_spike_correction(self, enabled):
        if not enabled:
            return
        if detect_all_spikes is None or correct_all_spikes is None:
            return

        for side in ["left", "right"]:
            key = f"{side}_kinematics"
            if key not in self.data:
                continue

            arr = self.data[key].cpu().numpy()
            spikes = detect_all_spikes(arr)
            corrected = correct_all_spikes(arr, spikes)
            self.data[key] = torch.from_numpy(corrected)

    # ============================================================
    # GPS FILTERING + MEAN REDUCTION
    # ============================================================    
    def _filter_and_reduce_gps(self, dist_threshold=2.5):
        x_ref = {"left": LEFT_REF.T, "right": RIGHT_REF.T}
        cycle_stats = []
        stats = {"nb_outliers": [], "nb_cycles_left": []}
        for side in ["left", "right"]:
            kin_key = f"{side}_kinematics"
            cnt_key = f"{side}_kinematics_count"
            gps_key = f"{side}_gps"

            if kin_key not in self.data:
                print(f"{kin_key} is not in self.data")
                continue
            session_ids = self.data["session_id"]
            kin = self.data[kin_key]
            counts = self.data[cnt_key]
            manual_gps = self.data[gps_key]
            self.data[gps_key] = compute_gps(kin[:,self.features], x_ref[side][self.features])
            gps = self.data[gps_key]

            kin_np = kin.cpu().numpy()
            counts_np = counts.cpu().numpy()
            gps_np = np.asarray(gps)  # convertir tout en array
            manual_gps = np.asarray(manual_gps)

            new_kin = []
            new_counts = []
            new_gps = []
            
            start = 0
            for i, c in enumerate(counts_np):
                c = int(c)
                # Slice exact des arrays pour cette session
                session_kin = kin_np[start:start + c]
                n_original = session_kin.shape[0]
                session_gps = gps_np[start:start + c]
                session_id = session_ids[i]
                mask_gps = session_gps <= 30
                kin_outliers, scores = detect_outliers_joint_deviation(
                    session_kin[:, self.features],          # restreindre aux joints GPS
                    deviation_threshold=dist_threshold,               # un seul paramètre à tuner
                )
                mask_kin = np.ones(c, dtype=bool)
                mask_kin[kin_outliers] = False

                mask = np.logical_and(mask_gps, mask_kin)
                start += c
                new_session_kin = session_kin[mask]
                new_session_gps = session_gps[mask]

                if self.visualize and session_id in self.visualize_session_ids:
                    visualize_session(session_kin, features=GPS_INDICES, hole_in_index=False, x_ref=None, sample_id=session_id)  #x_ref[side][self.features]
                    visualize_session(new_session_kin, features=GPS_INDICES, hole_in_index=False, x_ref=None, sample_id=f"{session_id}_{side}")

                n_final = len(new_session_kin)  # ← cycles après filtrage

                # ← Enregistrement des stats
                cycle_stats.append({
                    "session_id":  session_id,
                    "side":        side,
                    "n_original":  n_original,
                    "n_final":     n_final,
                    "n_removed":   n_original - n_final,
                    "pct_removed": round(100 * (n_original - n_final) / n_original, 1) if n_original > 0 else 0.0,
                    "previous_gps": np.mean(session_gps),
                    "new_gps": np.mean(new_session_gps),
                    "gps_diff": np.abs(np.mean(new_session_gps)-np.mean(session_gps))
                })
                new_counts.append(len(new_session_kin))
                new_gps.append(new_session_gps)

                if len(new_session_kin) > 0:
                    new_kin.append(new_session_kin)
                else:
                    print(f"NO CYCLE KEPT FOR SESSION {session_id}")
                    visualize_session(session_kin[:, ], features=GPS_INDICES, hole_in_index=False)
            # Concaténer toutes les cinématiques
            if len(new_kin) > 0:
                new_kin = np.concatenate(new_kin, axis=0)
            else:
                new_kin = np.zeros((0,) + kin_np.shape[1:])
            print(f"After GPS filtering for {side} side: {new_kin.shape[0]} cycles kept (out of {kin_np.shape[0]})")
            # Réassignation
            self.data[kin_key] = torch.from_numpy(new_kin)
            self.data[cnt_key] = torch.tensor(new_counts, dtype=torch.long)
            self.data[gps_key] = [torch.tensor(gps, dtype=torch.float32) for gps in new_gps]

        #self._write_cycle_stats(cycle_stats)

    def _write_cycle_stats(self, cycle_stats, path="cycle_filtering_stats.csv"):
        import csv
        fieldnames = ["session_id", "side", "n_original", "n_final", "n_removed", "pct_removed", "previous_gps", "new_gps", "gps_diff"]
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(cycle_stats)
        print(f"Stats de filtrage écrites dans : {path}  ({len(cycle_stats)} lignes)")

    def _compute_global_gps_stats(self) -> dict:
        """
        Calcule mean/std du GPS sur l'ensemble des cycles, par côté.
        À appeler avant tout filtrage.
        """
        stats = {}
        for side in ["left", "right"]:
            gps_key = f"{side}_gps"
            if gps_key not in self.data:
                continue
            all_gps = np.asarray(self.data[gps_key])
            # Exclure déjà les GPS > 30 (artefacts patents)
            valid = all_gps[all_gps <= 30]
            stats[side] = {
                "mean": float(np.mean(valid)),
                "std":  float(np.std(valid)),
            }
        return stats

    # ============================================================
    # DATES
    # ============================================================
    def _prepare_dates(self):
        self.dates_raw = self.data["date_consultation"]
        self.dates = np.array([self._to_datetime(d) for d in self.dates_raw])
        # Corriger les années aberrantes (ex: 5025 -> 2025)
        today_year = datetime.today().year
        corrected_dates = []
        for dt in self.dates:
            if dt is not None and dt.year > today_year:
                corrected_year = 2000 + int(str(dt.year)[1:]) % 100
                dt_corrected = dt.replace(year=corrected_year)
                dt = dt_corrected
            corrected_dates.append(dt)
        self.dates = np.array(corrected_dates)

    def _to_datetime(self, d):
        if isinstance(d, str):
            return datetime.fromisoformat(d)
        if isinstance(d, np.datetime64):
            return d.astype("datetime64[D]").astype(datetime)
        return d

    # ============================================================
    # START INDICES
    # ============================================================
    def _prepare_start_indices(self):
        self._start_indices = {}
        for k in self.data:
            if "kinematics_count" in k:
                counts = self.data[k]
                cumsum = torch.cumsum(counts, dim=0)
                start = torch.cat([torch.tensor([0]), cumsum[:-1]])
                self._start_indices[k] = start

    # ============================================================
    # FIELD SPLIT
    # ============================================================
    def _split_fields(self):
        self.left_fields = [f for f in self.data 
                            if (f.startswith("l") or f.endswith("_g") or 
                                f.endswith("_g1") or f.endswith("_g2"))]
        self.right_fields = [f for f in self.data 
                             if ((f.startswith("r") and not f.startswith("ro")) or
                                f.endswith("_d") or f.endswith("_d1") or f.endswith("_d2"))]
        self.base_fields = [
            f for f in self.data
            if f not in self.left_fields and f not in self.right_fields
        ]

    # ============================================================
    # IPP INDEX
    # ============================================================
    def _build_ipp_index(self):
        self.ipp_sessions = defaultdict(list)
        self.idx_to_ipp = {}

        for idx, sid in enumerate(self.session_ids):
            ipp = sid.split("-")[0]
            self.ipp_sessions[ipp].append((self.dates[idx], idx))
            self.idx_to_ipp[idx] = ipp

        for ipp in self.ipp_sessions:
            self.ipp_sessions[ipp].sort()
        
        if self.patient_subset is not None:
            self.ipps = [ipp for ipp in self.ipps if ipp in self.patient_subset]

    def get_number_of_patients(self):
        patients_with_pairs = set(pair["ipp"] for pair in self.pairs)
        patients_with_consecutive = set(pair["ipp"] for pair in self.pairs_consecutive)
        return len(patients_with_pairs), len(patients_with_consecutive), len(set(self.session_ids))

    def print_patient_etiology_counts(self):
        if "cause" not in self.data:
            raise ValueError("The dataset does not contain a 'cause' field.")
        if "sexe" not in self.data:
            raise ValueError("The dataset does not contain a 'sexe' field.")
        if len(self.data["cause"]) != len(self.session_ids):
            raise ValueError("'cause' and 'session_id' must have the same number of entries.")
        if len(self.data["sexe"]) != len(self.session_ids):
            raise ValueError("'sexe' and 'session_id' must have the same number of entries.")

        patient_ids_with_pairs = {pair["ipp"] for pair in self.pairs}
        patient_causes = {}
        patient_sexes = {}
        for session_id, cause, sex in zip(
            self.session_ids, self.data["cause"], self.data["sexe"]
        ):
            patient_id = str(session_id).split("-", 1)[0]
            if patient_id not in patient_ids_with_pairs:
                continue
            if isinstance(cause, torch.Tensor):
                cause = cause.item()
            if isinstance(sex, torch.Tensor):
                sex = sex.item()

            try:
                cause_code = int(cause)
                cause_label = next(
                    (label for label, code in ETIOLOGIES.items() if code == cause_code),
                    f"Unknown ({cause})",
                )
            except (TypeError, ValueError, OverflowError):
                cause_label = "Unknown"

            previous_cause = patient_causes.setdefault(patient_id, cause_label)
            if previous_cause != cause_label:
                raise ValueError(
                    f"Patient {patient_id} has inconsistent cause values: "
                    f"{previous_cause!r} and {cause_label!r}."
                )

            sex_label = {"m": "Male", "f": "Female"}.get(str(sex).strip().lower(), "Unknown")
            previous_sex = patient_sexes.setdefault(patient_id, sex_label)
            if previous_sex != sex_label:
                raise ValueError(
                    f"Patient {patient_id} has inconsistent sex values: "
                    f"{previous_sex!r} and {sex_label!r}."
                )

        patient_counts = Counter(patient_causes.values())
        counts = {
            etiology: patient_counts.get(etiology, 0)
            for etiology in ETIOLOGIES
        }
        print("Patient counts by etiology (cause):")
        for etiology, count in counts.items():
            print(f"  {etiology}: {count}")
        additional_counts = {
            etiology: count
            for etiology, count in patient_counts.items()
            if etiology not in counts
        }
        for etiology, count in sorted(additional_counts.items()):
            print(f"  {etiology}: {count}")
        sex_counts = Counter(patient_sexes.values())
        print("Patient counts by sex:")
        print(f"  Male: {sex_counts.get('Male', 0)}")
        print(f"  Female: {sex_counts.get('Female', 0)}")
        if sex_counts.get("Unknown", 0):
            print(f"  Unknown: {sex_counts['Unknown']}")
        return {**counts, **additional_counts}
    
    # ============================================================
    # PAIRS
    # ============================================================


    def compute_tabular_stats(self, pairs):
        """
        Compute mean and std for each tabular key across training data only.
        Tabular keys are fields that are not kinematics, kinematics_count, or gps.
        
        Args:
            train_indices: List/array of indices to use for computing statistics
        """
        EXCLUDED = {"left_kinematics", "left_kinematics_count", 
                   "right_kinematics", "right_kinematics_count"}
        
        # Collect all tabular values by key from training pairs only
        tabular_values = defaultdict(list)
        tabular_missing = defaultdict(lambda: {"nan": 0, "total": 0})
        
        for pair in pairs:
            idx_curr = pair["idx_curr"]
            session = self._get_session_by_idx(idx_curr)
            left_fields = session.get("left", {})
            right_fields = session.get("right", {})
            base_fields = session.get("base_info", {})

            for key, value in {**left_fields, **right_fields, **base_fields}.items():
                if key not in EXCLUDED and not key.endswith("_lengths"):
                    if isinstance(value, torch.Tensor):
                        if value.numel() != 1:
                            continue
                        v = value.item()
                    elif isinstance(value, (int, float)):
                        v = float(value)
                    else:
                        # Valeurs catégorielles (numpy string, etc.) → on enregistre juste les stats de missing
                        if isinstance(value, (np.str_, str)):
                            tabular_missing[key]["total"] += 1
                            if str(value).strip().lower() in ("nan", "none", ""):
                                tabular_missing[key]["nan"] += 1
                            continue
                        continue
                    tabular_missing[key]["total"] += 1
                    if np.isnan(v):
                        tabular_missing[key]["nan"] += 1
                        continue
                    if any(elem in key for elem in NUMERICAL_ZERO_IGNORED) and v == 0:
                        tabular_missing[key]["nan"] += 1
                        continue

                    tabular_values[key].append(v)

        # Compute mean and std for each key
        tabular_stats = {}
        for key, values in tabular_values.items():
            if len(values) > 0:
                values_array = np.array(values)
                valid_values = values_array[np.isfinite(values_array)]

                # --- Statistiques de valeurs manquantes ---
                total = tabular_missing[key]["total"]
                n_nan = tabular_missing[key]["nan"]
                missing_stats = {
                    "n_missing": n_nan,
                    "pct_missing": round(100 * n_nan / total, 2) if total > 0 else 0.0
                }
                # ------------------------------------------

                if any(elem in key for elem in NUMERICAL):
                    if len(valid_values) > 0:
                        tabular_stats[key] = {
                            "mean": float(np.mean(valid_values)),
                            "std": float(np.std(valid_values)),
                            **missing_stats
                        }
                elif any(elem in key for elem in NUMERICAL_ZERO_IGNORED):
                    if len(valid_values) > 0:
                        valid_values = valid_values[valid_values != 0]
                        tabular_stats[key] = {
                            "mean": float(np.mean(valid_values)),
                            "std": float(np.std(valid_values)),
                            **missing_stats
                        }
                elif any(elem in key for elem in ORDINAL):
                    if len(valid_values) > 0:
                        if "perimetre" in key:
                            valid_values = valid_values.clip(max=5000)
                        tabular_stats[key] = {
                            "max": valid_values.max(),
                            "min": valid_values.min(),
                            **missing_stats
                        }
                elif any(elem in key for elem in CATEGORICAL):
                    unique, counts = np.unique(valid_values, return_counts=True)
                    distribution = {str(u): int(c) for u, c in zip(unique, counts)}
                    tabular_stats[key] = {
                        "distribution": distribution,
                        **missing_stats
                    }
                elif any(elem in key for elem in BINARY):
                    unique, counts = np.unique(valid_values, return_counts=True)
                    distribution = {str(u): int(c) for u, c in zip(unique, counts)}
                    tabular_stats[key] = {
                        "distribution": distribution,
                        **missing_stats
                    }
        for key, m in tabular_missing.items():
            if key not in tabular_stats and m["total"] > 0:
                tabular_stats[key] = {
                    "n_missing": m["nan"],
                    "pct_missing": round(100 * m["nan"] / m["total"], 2)
                }
        return tabular_stats
    
    def _session_mean(self, gps_container, idx):
        try:
            val = gps_container[idx]  # récupère le tenseur du patient idx
        except Exception:
            return float('nan'), float('nan')
        
        if isinstance(val, torch.Tensor):
            if val.numel() == 0:
                return float('nan'), float('nan')
            mean = float(val.mean().item())
            std = float(val.std(unbiased=False).item())
            return mean, std
        else:
            arr = np.asarray(val)
            if arr.size == 0:
                return float('nan'), float('nan')
            return float(np.mean(arr)), float(np.std(arr))
        
    def _get_age_at_session(self, idx):
        """Retourne l'âge en années au moment de la session."""
        if "date_naissance" not in self.data:
            return None
        birth   = self._to_datetime(self.data["date_naissance"][idx])
        consult = self._to_datetime(self.data["date_consultation"][idx])
        return round((consult - birth).days / 365.25)

    def _months_between(self, earlier, later):
        months = (later.year - earlier.year) * 12 + (later.month - earlier.month)
        if later.day < earlier.day:
            months -= 1
        return months

    def _should_exclude_pair(self, left_delta, right_delta):
        if self.exclude_near_boundary is None:
            return False
        if self.exclude_near_boundary < 0:
            raise ValueError("exclude_near_boundary must be non-negative")
        return (
            abs(float(left_delta) - self.low) <= self.exclude_near_boundary
            or abs(float(right_delta) - self.low) <= self.exclude_near_boundary
        )

    def _create_pairs_and_stats(self):
        self.pairs_consecutive = []  # pour la validation
        self.pairs_all = []          # pour l'entraînement
        deltagps_all = []
        deltagps = []

        left_gps = self.data.get("left_gps", None)
        right_gps = self.data.get("right_gps", None)

        for ipp, sessions in self.ipp_sessions.items():
            for i in range(len(sessions)):
                date_curr, idx_curr = sessions[i]
                #age_curr = self._get_age_at_session(idx_curr)
                #if age_curr >= 18:
                #    continue

                for j in range(i + 1, len(sessions)):
                    date_next, idx_next = sessions[j]
                    #delta_t = self._months_between(date_curr, date_next)
                    delta_t = round((self.dates[idx_next] - date_curr).days / 30.4)
                    traitements_details = self.data.get("traitements_details", None)
                    has_traitement = 0
                    soustype, localisation = None, None
                    if traitements_details[idx_curr] is not None and traitements_details[idx_curr] != "nan":
                        tr = traitements_details[idx_curr].split(";")
                        for traitement in tr:
                            values = traitement.split("|")
                            date, soustype, localisation = values[0], values[1], values[2]
                            if date_curr < self._to_datetime(date) < date_next:
                                has_traitement += 1

                    mean_curr_left, _ = self._session_mean(left_gps, idx_curr)
                    mean_next_left, std_next_left = self._session_mean(left_gps, idx_next)
                    left_delta = mean_next_left - mean_curr_left

                    mean_curr_right, _ = self._session_mean(right_gps, idx_curr)
                    mean_next_right, std_next_right = self._session_mean(right_gps, idx_next)
                    right_delta = mean_next_right - mean_curr_right

                    self.n_total_pairs_before_filter += 1
                    if self._should_exclude_pair(left_delta, right_delta):
                        self.n_filtered_pairs += 1
                        continue

                    pair = {
                        "ipp": ipp,
                        "idx_curr": idx_curr,
                        "idx_next": idx_next,
                        "session_id_curr": self.session_ids[idx_curr],
                        "session_id_next": self.session_ids[idx_next],
                        "delta_t": delta_t,
                        "left_deltagps": left_delta,
                        "right_deltagps": right_delta,
                        "left_deltagps_std": std_next_left,
                        "right_deltagps_std": std_next_right,
                        "traitement": has_traitement,
                        "soustype": soustype,
                        "localisation": localisation,
                        "is_consecutive": (j == i + 1),  # utile pour debug
                        "is_augmented": False
                    }

                    self.pairs_all.append(pair)
                    deltagps_all.extend([left_delta, right_delta])
                    if (delta_t >= self.min and delta_t <= self.max): #j == i+1 (add this for pure consecutive pairs. article was written based on pure consecutive pairs)
                    #if delta_t >= self.min and delta_t <= self.max:
                        self.pairs_consecutive.append(pair)
                        deltagps.append(left_delta)
                        deltagps.append(right_delta)

        # Par défaut, self.pairs pointe vers toutes les paires
        # On switche selon le mode via set_mode()
        self.pairs = self.pairs_all

        def print_delta_gps_stats(label, values):
            values = torch.tensor(values)
            if values.numel() == 0:
                print(f"{label} delta GPS: no data available")
                return float("nan"), float("nan")

            min_value = float(torch.min(values))
            max_value = float(torch.max(values))
            mean_value = float(torch.mean(values))
            std_value = float(torch.std(values))
            above_threshold = values[values > self.low]
            below_threshold = values[values < self.low]
            above_mean = float(torch.mean(above_threshold))
            above_std = float(torch.std(above_threshold))
            below_mean = float(torch.mean(below_threshold))
            below_std = float(torch.std(below_threshold))
            print(
                f"{label} delta GPS: min={min_value:.4f}, max={max_value:.4f}, "
                f"mean={mean_value:.4f}, std={std_value:.4f}\n"
                f"{label} delta GPS > {self.low}: mean={above_mean:.4f}, std={above_std:.4f}\n"
                f"{label} delta GPS < {self.low}: mean={below_mean:.4f}, std={below_std:.4f}"
            )
            return mean_value, std_value

        self.mean_deltagps, self.std_deltagps = print_delta_gps_stats(
            "Whole dataset", deltagps_all
        )
        consecutive_mean, consecutive_std = print_delta_gps_stats(
            "Consecutive pairs", deltagps
        )
        self.mean_deltagps = consecutive_mean
        self.std_deltagps = consecutive_std

        if self.exclude_near_boundary is not None:
            print(
                f"Excluded {self.n_filtered_pairs}/{self.n_total_pairs_before_filter} pairs near the boundary "
                f"{self.low} with margin {self.exclude_near_boundary}"
            )

    def set_mode(self, mode: str):
        """
        'train' → toutes les paires valides (augmentation)
        'val'   → paires consécutives uniquement
        """
        assert mode in ("train", "val"), "mode doit être 'train' ou 'val'"
        if mode == "train":
            self.pairs = self.pairs_all
        else:
            self.pairs = self.pairs_consecutive

    def compute_kinematics_stats(self, pairs):
        """
        pairs : liste de dicts de paires (pas des indices)
        """
        left_kinematics_list = []
        right_kinematics_list = []

        for pair in pairs:
            idx_curr = pair["idx_curr"]

            if "left_kinematics" in self.data:
                count_field = "left_kinematics_count"
                if count_field in self.data:
                    count = self.data[count_field][idx_curr]
                    start = self._start_indices[count_field][idx_curr]
                    left_kin = self.data["left_kinematics"][start:start + count]
                    if left_kin.numel() > 0:
                        left_kinematics_list.append(left_kin)

            if "right_kinematics" in self.data:
                count_field = "right_kinematics_count"
                if count_field in self.data:
                    count = self.data[count_field][idx_curr]
                    start = self._start_indices[count_field][idx_curr]
                    right_kin = self.data["right_kinematics"][start:start + count]
                    if right_kin.numel() > 0:
                        right_kinematics_list.append(right_kin)

        self.kin_stats_left = {}
        if left_kinematics_list:
            left_kin_all = torch.cat(left_kinematics_list, dim=0)
            mean_left = torch.mean(left_kin_all[:, self.features], dim=(0, 2))
            std_left  = torch.std(left_kin_all[:, self.features],  dim=(0, 2))
            self.kin_stats_left = {"mean": mean_left, 
                                "std": torch.clamp(std_left, min=1e-8)}

        self.kin_stats_right = {}
        if right_kinematics_list:
            right_kin_all = torch.cat(right_kinematics_list, dim=0)
            mean_right = torch.mean(right_kin_all[:, self.features], dim=(0, 2))
            std_right  = torch.std(right_kin_all[:, self.features],  dim=(0, 2))
            self.kin_stats_right = {"mean": mean_right, 
                                    "std": torch.clamp(std_right, min=1e-8)}

    # ============================================================
    # FETCH SESSION
    # ============================================================
    def _get_session_by_idx(self, idx):

        base = {}
        left = {}
        right = {}

        for f in self.base_fields:
            val = self.data[f][idx]
            if isinstance(val, (np.str_, str)):
                try:
                    base[f] = torch.tensor(float(val), dtype=torch.float32)
                except ValueError:
                    base[f] = torch.tensor(float("nan"), dtype=torch.float32)
            else:
                base[f] = val

        # Age
        if "date_naissance" in base:
            base["age"] = self._get_age_at_session(idx)

        # Sexe encoding
        if "sexe" in base:
            s = str(base["sexe"]).lower()
            base["sexe"] = torch.tensor(0.0 if s == "m" else 1.0)

        base.pop("date_naissance", None)
        base.pop("date_consultation", None)
        base.pop("id", None)
        base.pop("origine", None)

        for fields, container in [(self.left_fields, left),
                                  (self.right_fields, right)]:

            for f in fields:

                if "kinematics" in f and "count" not in f:
                    count_field = f.replace("kinematics", "kinematics_count")
                    count = int(self.data[count_field][idx])
                    start = int(self._start_indices[count_field][idx])
                    kin = self.data[f][start:start + count]

                    if self.features is not None:
                        kin = kin[:, self.features]

                    container[f] = kin
                else:
                    val = self.data[f][idx]
                    if isinstance(val, torch.Tensor):
                        container[f] = val.float()
                    elif isinstance(val, (np.str_, str)):
                        try:
                            container[f] = torch.tensor(float(val), dtype=torch.float32)
                        except ValueError:
                            container[f] = torch.tensor(float("nan"), dtype=torch.float32)
                    else:
                        container[f] = torch.tensor(val, dtype=torch.float32)

        return {"base_info": base, "left": left, "right": right}

    # ============================================================

    def __getitem__(self, idx):
        pair = self.pairs[idx]
        return {
            "pair_info": pair,
            "current": self._get_session_by_idx(pair["idx_curr"]),
            "next": self._get_session_by_idx(pair["idx_next"]),
        }

    def __len__(self):
        return len(self.pairs)

def collate_pair_fn_full(batch):
    
    batch_dict = {
        "pair_info": {
            "ipp": [],
            "delta_t": [],
            "traitement": [],
            "session_id_curr": [],
            "session_id_next": [],
            "left_deltagps": [],
            "right_deltagps": [],
            "left_deltagps_std": [],
            "right_deltagps_std": [],
            "is_augmented": []
        },
        "current": {"base_info": {}, "left": {}, "right": {}},
        "next":    {"base_info": {}, "left": {}, "right": {}}
    }
    # Extract pair metadata
    for item in batch:
        pair_info = item["pair_info"]
        batch_dict["pair_info"]["ipp"].append(pair_info.get("ipp"))
        batch_dict["pair_info"]["delta_t"].append(pair_info.get("delta_t"))
        batch_dict["pair_info"]["traitement"].append(pair_info.get("traitement"))
        batch_dict["pair_info"]["session_id_curr"].append(pair_info.get("session_id_curr"))
        batch_dict["pair_info"]["session_id_next"].append(pair_info.get("session_id_next"))
        batch_dict["pair_info"]["left_deltagps"].append(pair_info.get("left_deltagps"))
        batch_dict["pair_info"]["right_deltagps"].append(pair_info.get("right_deltagps"))
        batch_dict["pair_info"]["left_deltagps_std"].append(pair_info.get("left_deltagps_std"))
        batch_dict["pair_info"]["right_deltagps_std"].append(pair_info.get("right_deltagps_std"))
        batch_dict["pair_info"]["right_deltagps_std"].append(pair_info.get("is_augmented"))

    # =====================================================
    # PAIR INFO
    # =====================================================
    INTERNAL_KEYS = {"left_kin_aug", "right_kin_aug", "is_augmented"}
    pair_keys = [k for k in batch[0]["pair_info"].keys() 
                 if k not in INTERNAL_KEYS]

    for key in pair_keys:
        values = [item["pair_info"][key] for item in batch]

        if isinstance(values[0], (float, int)):
            batch_dict["pair_info"][key] = torch.tensor(values, dtype=torch.float32)
        else:
            batch_dict["pair_info"][key] = values

    # =====================================================
    # SESSIONS
    # =====================================================

    for split in ["current", "next"]:
        sessions = [item[split] for item in batch]

        for category in ["base_info", "left", "right"]:
            fields = sessions[0][category].keys()

            for field in fields:
                if field == "session_id" or field == "origine":
                    continue
                values = [s[category][field] for s in sessions]

                # -----------------------------
                # KINEMATICS (variable length)
                # -----------------------------
                if "kinematics" in field and "count" not in field:
                    padded, lengths = collate_kinematics(values)
                    batch_dict[split][category][field] = padded
                    batch_dict[split][category][field + "_lengths"] = lengths

                # -----------------------------
                # EVERYTHING ELSE (scalar tensor)
                # TODO: processing selon scale/categorical/numerical ?
                # -----------------------------
                else:
                    # Detect variable-length tensors or arrays (e.g. left_gps, right_gps)
                    if isinstance(values[0], (np.ndarray, list)) and not isinstance(values[0], (int, float)):
                        batch_dict[split][category][field] = [
                            torch.tensor(v, dtype=torch.float32) if not isinstance(v, torch.Tensor) else v
                            for v in values
                        ]
                    elif isinstance(values[0], torch.Tensor) and values[0].numel() > 1:
                        # Liste de tenseurs longueur variable -> garder comme liste
                        batch_dict[split][category][field] = values
                    else:
                        def to_float(v):
                            if isinstance(v, str):
                                try:
                                    return float(v)
                                except ValueError:
                                    return float('nan')
                            elif isinstance(v, (int, float, np.number)):
                                return float(v)
                            elif isinstance(v, torch.Tensor) and v.numel() == 1:
                                return float(v.item())
                            else:
                                return float('nan')
                        values_float = [to_float(v) for v in values]
                        batch_dict[split][category][field] = torch.tensor(values_float, dtype=torch.float32)

    return batch_dict

def collate_kinematics(values):
    tensors = [
        v if isinstance(v, torch.Tensor)
        else torch.tensor(v, dtype=torch.float32)
        for v in values
    ]
    lengths = torch.tensor([t.shape[0] for t in tensors], dtype=torch.long)
    padded = torch.nn.utils.rnn.pad_sequence(
        tensors,
        batch_first=True,
        padding_value=0.0
    )

    return padded, lengths

import matplotlib.pyplot as plt
from utils.gps_utils import GPS_INDICES
from utils.joint_utils import LEFT_ANGLES
if __name__ == "__main__":
    print("Loading dataset...")
    #plot_threshold_sensitivity("data/npz_datasets/All_dataset.npz", features=GPS_INDICES)
    loader = SessionDataset("data/npz_datasets/Updated_dataset.npz", features=GPS_INDICES, filter_threshold=3.5, visualize=False)
    loader.print_patient_etiology_counts()
    """
    print(f"Dataset loaded with {len(loader)} pairs\n")
    print(len(loader.pairs_consecutive), "consecutive pairs")
    print(len(loader.ipp_sessions), "unique patients")
    # Test single item
    """
    """
    delta_t_list = []
    for pair in loader.pairs:
        delta_t_list.append(pair["delta_t"])

    #plt.figure(figsize=(6, 4))
    #plt.hist(delta_t_list, bins=100)
    #plt.axvline(18, ymax=80, color='r', linestyle='--')
    #plt.axvline(36, ymax=80, color='r', linestyle='--')
    #plt.xlabel("Valeur")
    #plt.ylabel("Fréquence")
    #plt.show()
    
    # Test collate function with DataLoader
    dataloader = DataLoader(loader, batch_size=4, collate_fn=collate_pair_fn_full)
    print(dataloader)
    
    for batch_idx, batch in enumerate(dataloader):
        print(f"    Current batch keys: {batch['current'].keys()}")
        print(f"    Next batch keys: {batch['next'].keys()}")
        pair_infos = batch["pair_info"]  # ippe, session_ids, deltagps, etc.
        current_kinematics = batch["current"]["left"]["left_kinematics"]  # (batch_size, num_cycles, T, features)
        current_kinematics_count = batch["current"]["left"]["left_kinematics_count"]  # (batch_size,)
        # Check shapes and types
        for category in ["base_info", "left", "right"]:
            print(f"\n    Current {category}:")
            for (field, data), (field_nxt, data_nxt) in zip(batch["current"][category].items(),batch["next"][category].items()):
                if isinstance(data, torch.Tensor):
                    print(f"   Curr {field}: {data.shape}, next {field_nxt}: {data_nxt.shape}")
                else:
                    print(f"  Curr  {field}: list, length {len(data)}, next {field_nxt}: list, length {len(data_nxt)}")
        
        break
    
    """
    # Visualize sessions using plot_utils
    # Get the pair indices
    for pair in loader.pairs[:1]:
            print(pair)
            idx_curr = pair["idx_curr"]
            idx_next = pair["idx_next"]
            kinematics_field = "left_kinematics"
            kinematics = loader.data[kinematics_field]
            count = loader.data["left_kinematics_count"]
            # Extract sessions

            session_curr = kinematics[sum(count[:idx_curr]):sum(count[:idx_curr])+count[idx_curr]]  # Keep (1, C, T) shape for visualization
            session_next = kinematics[sum(count[:idx_next]):sum(count[:idx_next])+count[idx_next]]
            
            print(f"Current session shape: {session_curr[:,LEFT_ANGLES].shape}")
            print(f"Next session shape: {session_next[:,LEFT_ANGLES].shape}")
            
            # Visualize both sessions
            visualize_session(
                session_curr[:,LEFT_ANGLES], 
                features=LEFT_ANGLES, 
                sample_id=f"{pair['session_id_curr']}_current",
                x_ref = LEFT_REF.T,
                hole_in_index=False
            )
            
            visualize_session(
                session_next[:,LEFT_ANGLES], 
                features=LEFT_ANGLES, 
                sample_id=f"{pair['session_id_next']}_next",
                x_ref = LEFT_REF.T,
                hole_in_index=False
            )
    #"""