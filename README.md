# PerovskiteAI – data, models and code for "PerovskiteAI"

Datasets, data partitions, trained models and code accompanying the manuscript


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
  1 = grain boundaries, 2 = interface. The 18 model inputs 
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

These models remain available through the [web server](https://gitlabnsclbio.jbnu.ac.kr/perovskiteai/database/).

## Contact

Basir Akbar (akbar_basir786@jbnu.ac.kr) and Asad Khan (asadkhan@njupt.edu.cn) 
