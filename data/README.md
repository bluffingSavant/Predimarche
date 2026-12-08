# Data

## Included

`LKinematics_Ref.npy` and `RKinematics_Ref.npy` are the left and right reference curves used to compute the GPS (15 Plug-in-Gait angles × 101 samples of the gait cycle). They are cohort-level curves and contain no individual data.

## Not included: the session dataset

The clinical dataset is not distributed. The training script reads one `.npz` file (default `data/npz_datasets/Updated_dataset.npz`, set with `data_path`) containing one entry per session and one entry per gait cycle:

| Array | Shape | Content |
|---|---|---|
| `left_kinematics`, `right_kinematics` | (cycles, 15, 101) float | Plug-in-Gait angles (degrees) of each gait cycle, time-normalised to 101 samples. Cycles of a session are stored consecutively, sessions in the same order as `session_id`. |
| `left_kinematics_count`, `right_kinematics_count` | (sessions,) int | Number of cycles of each session for that side. |
| `left_gps`, `right_gps` | (cycles,) float | GPS of each cycle. |
| `session_id` | (sessions,) str | `<patient id>-<session id>`. Sessions sharing a patient id are paired. |
| `date_consultation`, `date_naissance` | (sessions,) str | Session date and date of birth, `YYYY-MM-DD`. |
| `sexe` | (sessions,) str | `m` or `f`. |
| `cause` | (sessions,) str | Etiology code `0`–`7`, see `ETIOLOGIES` in `utils/pipeline_config.py`. |
| `traitements_details` | (sessions,) str | Treatments as `YYYY-MM-DD\|type\|location` entries separated by `;`, or `nan`. Used to count treatments between paired sessions. |
| Other arrays | (sessions,) | Clinical examination and spatio-temporal parameters used as tabular features (strength, spasticity, range of motion, functional scales…). The list and grouping are in `utils/tabular_utils.py`. Only needed when `feature_mode` is `hybrid` or `tabular_only`. |

The 15 angle channels follow the order in `utils/joint_utils.py`.
