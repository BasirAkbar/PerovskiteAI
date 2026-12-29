# PerovskiteAI – data, models and code for "PerovskiteAI" (EAAI-26-23617)

Datasets, data partitions, trained models and code accompanying the manuscript
*An Integrated Artificial Intelligence-Powered Platform Unifying Experimental Data and Machine Learning for Accelerated Perovskite Solar Cell Discovery*.

## Web server

https://gitlabnsclbio.jbnu.ac.kr/perovskiteai/database/ (free, no registration)

## Contents

```
PerovskiteAI/
├── README.md
├── LICENSE
├── requirements.txt              main environment (Python 3.12)
├── requirements_rp_dj.txt        legacy environment for the original RP/DJ pickle (Python 3.10)
├── data/<module>/<module>_v1.0.csv
├── splits/<module>/<target>_split.csv
├── models/<module>/<target>.<pkl|pth>   plus scalers and encoder
├── scripts/
│   ├── train_<module>.py
│   ├── evaluate_<module>.py
│   ├── cross_validation.py
│   ├── predict.py
│   ├── common.py, nested_pipeline.py    shared code
│   └── model_registry.json              inputs, units and test metrics of each model
├── examples/                     one real test-set row per included model
└── checksums.txt                 SHA-256 of every file in data/, splits/ and models/
```

## Data

Version **v1.0 (December 2026)**.

| Module | Folder | Records | Source |
|---|---|---:|---|
| Recombination losses | `recombination` | 2,470,491 | Le Corre et al. 2021; Akbar et al. 2024, 2025b |
| SOFC cathode | `sofc` | 2,145 | Jacobs et al. 2018 |
| Lead-free double perovskite | `lead_free` | 540 | Im et al. 2019 |
| PCE prediction | `pce` | 1,868 | Yang et al. 2025 |
| Composition discovery | `composition` | 248 | Yan et al. 2022 |
| HTM structure | `htm` | 360 (HOMO 332, LUMO 300) | Agafonova et al. 2025 |
| Hysteresis | `hysteresis` | 1,215 | Parayil Shaji & Tress 2025; Jacobsson et al. 2022 |
| Crystal structure | `crystal_structure` | 122 | Alfares et al. 2025 |
| 2D layered (RP/DJ) | `rp_dj` | 264 (104 RP, 160 DJ) | Akbar et al. 2025a |
| Low-lead Zn | `low_lead_zn` | 2,500 | Kaur et al. 2023 |

- The recombination dataset exceeds 100 MB even when compressed losslessly. Download it from
  https://gitlabnsclbio.jbnu.ac.kr/perovskiteai/static/Recombination_losses.csv and save it as
  `data/recombination/recombination_v1.0.csv`, or pass `--data PATH`. Labels: 0 = band-to-band,
  1 = grain boundaries, 2 = interface. The 18 model inputs exclude `frac_recLan`.
- RP/DJ label coding: **0 = RP** (RP, nRP), **1 = DJ** (DJ, nDJ), in column `label`. The source column `Type` uses 1 and 2.
- The composition dataset uses the corrected column labels (bandgap, ΔHOMO, ΔLUMO) from Table S1 of Yan et al. 2022.
- The lead-free dataset holds the 116 descriptors used by the models.

## Data partitions

Each split file lists `row_index` (0-based row of the dataset), `set` and, where used for
group-based cross-validation, `group`. Rows keep the order used in training.

| Module | Train / test | Method | Seed | CV grouping |
|---|---|---|---|---|
| recombination | 1,667,581 + 185,287 val / 617,623 | predefined 75/25; 10% stratified validation | 42 (validation) | k-means clusters |
| sofc | 1,549 + 274 val / 322 | random 85/15; final fit on train + val | 42 | A-site element |
| lead_free | 459 / 81 | random 85/15 | 42 | B(III) element |
| pce | 1,494 / 374 | random 80/20 | 4156 | publication |
| composition | 210 / 38 | random 85/15 | 42 | publication |
| htm | 282/50 (HOMO), 255/45 (LUMO), 306/54 (others) | group split by canonical SMILES, 15% | 42 | Bemis–Murcko scaffold |
| hysteresis | 972 / 243 | 80/20, stratified by target quintile | 33 | publication (DOI) |
| crystal_structure | 98 / 24 | fixed order of the source dataset | – | B-site element |
| rp_dj | 211 / 53 | 80/20 with 10-fold stratified CV inside the training part | not recovered | spacer cation |
| low_lead_zn | 2,000 / 500 | random 80/20 | 42 | k-means parameter cluster |

For RP/DJ, seeds 0–2000 of `train_test_split` (with and without stratification) did not reproduce the
original test set, so no split file is provided. `train_rp_dj.py` uses a new stratified split (seed 42).
PCE and hysteresis records that could not be linked to one publication form single-row groups.

## How to reproduce

**Install** (Python 3.12.10):

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` pins the environment in which the released models were evaluated and the
cross-validation results were produced. `requirements_rp_dj.txt` (Python 3.10.19) is needed only to load
the original RP/DJ pickle, which requires scikit-learn < 1.3; the scripts here run in the main environment.

**Evaluate** a model on its test split:

```bash
python scripts/evaluate_sofc.py
python scripts/evaluate_recombination.py --data path/to/Recombination_losses.csv
```

**Cross-validate** (`--mode repeated | group | nested | coverage`):

```bash
python scripts/cross_validation.py --module crystal_structure --target lattice_constant --mode repeated
python scripts/cross_validation.py --module hysteresis --target hysteresis_index --mode group
python scripts/cross_validation.py --module composition --target bandgap --mode nested
python scripts/cross_validation.py --module pce --target pce --mode coverage
```

For composition and HTM, the training scripts and `--mode nested` / `--mode group` use the leakage-safe
pipeline behind Table S7. Stacking models and the
Transformer are slow; `--max-folds 1` gives a quick check. The Table S7 coverage values for PCE, low-lead Zn,
composition and HTM were computed with earlier model versions, so reruns can differ slightly.

**Retrain** (optional; output goes to `outputs/`): `python scripts/train_pce.py --target pce`

**Predict**:

```bash
python scripts/predict.py --list
python scripts/predict.py --module pce --target pce --input examples/pce_pce.csv --output predictions.csv
python scripts/predict.py --module recombination --target recombination_type --show-inputs
```

- Columns must appear in the required order and units. Classifiers return the class and probabilities;
  regressors return the value ± 2 × test RMSE.
- Recombination: enter Jsc as a positive value in mA cm⁻² and GB_tr as a non-negative value. Conversion to
  training units (Jsc × −10, GB_tr negated) is automatic.
- SOFC and lead-free: a single `formula` column is also accepted and converted to descriptors.
- PCE: categorical inputs accept integer codes or category names from `models/pce/pce_label_encoder.json`.

## Included models

| Module | Target | Algorithm | Model file | Test metric (manuscript) |
|---|---|---|---|---|
| recombination | recombination_type | Transformer | `models/recombination/recombination_type.pth` | Accuracy 0.88 |
| sofc | bandgap | Extra Trees | `models/sofc/bandgap.pkl` | R² 0.96 |
| sofc | charge_transfer_gap | Extra Trees | `models/sofc/charge_transfer_gap.pkl` | R² 0.87 |
| sofc | energy_above_hull | Stacking | `models/sofc/energy_above_hull.pkl` | R² 0.79 |
| sofc | formation_energy | SVR | `models/sofc/formation_energy.pkl` | R² 0.97 |
| lead_free | bandgap | Stacking | `models/lead_free/bandgap.pkl` | R² 0.56 |
| pce | pce | Random Forest | `models/pce/pce.pkl` | R² 0.74 |
| hysteresis | hysteresis_index | Random Forest | `models/hysteresis/hysteresis_index.pkl` | R² 0.61 |

`energy_above_hull` is in meV/atom (test MAE 19.5, RMSE 48.8). Scalers are shipped only for models
trained on standardized inputs.

## Models not included in this release

These models remain available through the [web server](https://gitlabnsclbio.jbnu.ac.kr/perovskiteai/database/).
Their datasets and training scripts are included.

| Module | Target | Reason |
|---|---|---|
| sofc | o_p_band_center | Reproduces Table 3 (R² 0.95) but exceeds 100 MB. [Download](https://gitlabnsclbio.jbnu.ac.kr/perovskiteai/static/Op_band_centre_best.pkl) and pass `--model-file`. |
| pce | bandgap | Saved model's test R² differs from Table 3 by more than 0.01 |
| lead_free | formation_energy | Saved model's test R² differs from Table 3 by more than 0.01 |
| crystal_structure | lattice_constant | Saved model's test R² differs from Table 3 by more than 0.01 |
| composition | bandgap, voc, jsc | Saved models' test R² differs from Table 3 by more than 0.01 |
| htm | homo, lumo, voc, jsc, ff, pce | Original model files were affected by data leakage; leakage-free models do not match Table 3 |
| low_lead_zn | pce, voc, jsc, ff | The saved PCE, Voc and Jsc files are duplicates of the FF file |
| rp_dj | phase | Exact hold-out split not recoverable |

## Licence

Code: [MIT](LICENSE). Datasets and models: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Third-party data remain subject to their original licences.

## How to cite

Akbar, B., Khan, A., Chong, K.T., Tayara, H. An Integrated Artificial Intelligence-Powered Platform Unifying
Experimental Data and Machine Learning for Accelerated Perovskite Solar Cell Discovery.
*Engineering Applications of Artificial Intelligence* (manuscript EAAI-26-23617; to be updated after publication).

Please also cite the original data sources:

- Agafonova et al. 2025. Mater. Des. 259, 114806. https://doi.org/10.1016/j.matdes.2025.114806
- Akbar et al. 2024. iScience 27, 109200. https://doi.org/10.1016/j.isci.2024.109200
- Akbar et al. 2025a. Battery Energy 4, e20240040. https://doi.org/10.1002/bte2.20240040
- Akbar et al. 2025b. Eng. Appl. Artif. Intell. 153, 110909. https://doi.org/10.1016/j.engappai.2025.110909
- Alfares et al. 2025. Eng. Appl. Artif. Intell. 141, 109747. https://doi.org/10.1016/j.engappai.2024.109747
- Im et al. 2019. npj Comput. Mater. 5, 37. https://doi.org/10.1038/s41524-019-0177-0
- Jacobs et al. 2018. Adv. Energy Mater. 8, 1702708. https://doi.org/10.1002/aenm.201702708
- Jacobsson et al. 2022. Nat. Energy 7, 107–115. https://doi.org/10.1038/s41560-021-00941-3
- Kaur et al. 2023. Sol. Energy 264, 112055. https://doi.org/10.1016/j.solener.2023.112055
- Le Corre et al. 2021. Cell Rep. Phys. Sci. 2, 100346. https://doi.org/10.1016/j.xcrp.2021.100346
- Parayil Shaji & Tress 2025. Energy and AI 20, 100503. https://doi.org/10.1016/j.egyai.2025.100503
- Yan et al. 2022. Nano Energy 99, 107394. https://doi.org/10.1016/j.nanoen.2022.107394
- Yang et al. 2025. Adv. Funct. Mater. 35, 2410419. https://doi.org/10.1002/adfm.202410419

## Contact

Kil To Chong (kitchong@jbnu.ac.kr) and Hilal Tayara (hilaltayara@jbnu.ac.kr), Jeonbuk National University.
