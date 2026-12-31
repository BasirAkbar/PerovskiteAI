# PerovskiteAI

Datasets, data partitions, trained models and code of the PerovskiteAI platform.

## Web server

https://gitlabnsclbio.jbnu.ac.kr/perovskiteai/database/ (free, no registration)

## Contents

```
PerovskiteAI/
├── README.md
├── LICENSE
├── requirements.txt                     Python 3.12
├── checksums.txt                        SHA-256 of every file in data/, splits/ and models/
├── data/<module>/<module>_v1.0.csv      datasets, version 1.0 (December 2026)
├── splits/<module>/<target>_split.csv   training / validation / test partitions
├── models/<module>/<target>.<pkl|pth>   trained models with scalers and encoder
├── scripts/
│   ├── train_<module>.py
│   ├── evaluate_<module>.py
│   ├── cross_validation.py
│   ├── predict.py
│   ├── common.py, nested_pipeline.py    shared code
│   └── model_registry.json              inputs, units and test metrics
└── examples/                            one test-set row per released model
```

## Data

| Module | Folder | Records collected | Records after preprocessing |
|---|---|---:|---:|
| Recombination losses | `recombination` | 2,470,491 | 2,470,491 |
| SOFC cathode | `sofc` | 2,145 | 2,145 |
| Lead-free double perovskite | `lead_free` | 540 | 540 |
| PCE prediction | `pce` | 2,079 | 1,868 |
| Composition discovery | `composition` | 250 | 248 |
| HTM structure | `htm` | 360 | 360 (HOMO 332, LUMO 300) |
| Hysteresis | `hysteresis` | 1,228 | 1,215 |
| Crystal structure | `crystal_structure` | 122 | 122 |
| 2D layered (RP/DJ) | `rp_dj` | 264 (104 RP, 160 DJ) | 264 (104 RP, 160 DJ) |
| Low-lead Zn | `low_lead_zn` | 2,500 | 2,500 |
| **Total** | | **2,479,979** | **2,479,753** |

- **Recombination losses:** the dataset is larger than 100 MB. Download it from
  https://gitlabnsclbio.jbnu.ac.kr/perovskiteai/static/Recombination_losses.csv and save it as
  `data/recombination/recombination_v1.0.csv`, or pass `--data PATH`.
  - Class labels: 0 = band-to-band, 1 = grain boundaries, 2 = interface.
  - The 18 model inputs are: n, Voc1.00, Jsc1.00, FF1.00, GB_tr, R2w, and Voc, Jsc and FF at 0.10, 0.18,
    0.32 and 0.56 sun (Voc0.10, Jsc0.10, FF0.10, Voc0.18, Jsc0.18, FF0.18, Voc0.32, Jsc0.32, FF0.32,
    Voc0.56, Jsc0.56, FF0.56).
  - The column `frac_recLan` is part of the dataset but is not a model input.
- **Lead-free double perovskite:** the dataset contains the 116 composition descriptors used by the models.
- **2D layered (RP/DJ):** the 8 model inputs are q, d(OA), d(LS), Mol.Wt, Elem.Anal(N), λ, σ2 and Type(OSN).

## Data partitions

Each split file lists `row_index` (0-based row of the dataset), `set` (train, validation or test) and, where
used for group-based cross-validation, `group`.

| Module | Train / test | Method | Seed | Cross-validation grouping |
|---|---|---|---|---|
| recombination | 1,667,581 + 185,287 val / 617,623 | predefined 75/25; 10% stratified validation | 42 | k-means clusters |
| sofc | 1,549 + 274 val / 322 | random 85/15; final fit on train + val | 42 | A-site element |
| lead_free | 459 / 81 | random 85/15 | 42 | B(III) element |
| pce | 1,494 / 374 | random 80/20 | 4156 | publication |
| composition | 210 / 38 | random 85/15 | 42 | publication |
| htm | 282/50 (HOMO), 255/45 (LUMO), 306/54 (others) | group split by canonical SMILES, 15% | 42 | Bemis–Murcko scaffold |
| hysteresis | 972 / 243 | 80/20, stratified by target quintile | 33 | publication (DOI) |
| crystal_structure | 98 / 24 | predefined order of the dataset | – | B-site element |
| rp_dj | 211 / 53 | stratified 80/20 (created by `train_rp_dj.py`) | 42 | spacer cation |
| low_lead_zn | 2,000 / 500 | random 80/20 | 42 | k-means parameter cluster |

## Models in this release

| Module | Target | Algorithm | File |
|---|---|---|---|
| Recombination losses | Recombination type (3 classes) | Transformer | `models/recombination/recombination_type.pth` |
| SOFC cathode | Bandgap | Extra Trees | `models/sofc/bandgap.pkl` |
| SOFC cathode | Charge-transfer gap | Extra Trees | `models/sofc/charge_transfer_gap.pkl` |
| SOFC cathode | Energy above hull | Stacking | `models/sofc/energy_above_hull.pkl` |
| SOFC cathode | Formation energy | SVR | `models/sofc/formation_energy.pkl` |
| Lead-free double perovskite | Bandgap | Stacking | `models/lead_free/bandgap.pkl` |
| PCE prediction | PCE | Random Forest | `models/pce/pce.pkl` |
| Hysteresis | Hysteresis index | Random Forest | `models/hysteresis/hysteresis_index.pkl` |

## Models available through the web server

| Module | Targets |
|---|---|
| SOFC cathode | O p-band centre |
| Lead-free double perovskite | Formation energy |
| PCE prediction | Bandgap |
| Composition discovery | Bandgap, Voc, Jsc |
| HTM structure | HOMO, LUMO, Voc, Jsc, FF, PCE |
| Crystal structure | Lattice constant |
| 2D layered (RP/DJ) | Phase (RP or DJ) |
| Low-lead Zn | PCE, Voc, Jsc, FF |

The datasets, data partitions and training scripts of these modules are included in this repository.

## How to use

**Install** (Python 3.12.10):

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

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

- Columns must appear in the required order and units (`--show-inputs` lists them).
- Classifiers return the class and class probabilities; regressors return the value ± 2 × test RMSE.
- Recombination: enter Jsc as a positive value in mA cm⁻² and GB_tr as a non-negative value; conversion to
  the training units is automatic.
- SOFC and lead-free: a single `formula` column is also accepted and converted to descriptors.
- PCE: categorical inputs accept integer codes or the category names in `models/pce/pce_label_encoder.json`.

## Licence

PerovskiteAI
Copyright (c) 2026 Basir Akbar, Asad Khan, Kil To Chong and Hilal Tayara

This work (code, datasets and trained models) is licensed under the
Creative Commons Attribution-NonCommercial 4.0 International License
(CC BY-NC 4.0).

FOR RESEARCHERS AND OTHER USERS
You may, for non-commercial purposes:
- use, share and adapt the code, datasets and trained models;
- train, test and compare your own machine learning models with them;
- reproduce the results of this work.
Please give appropriate credit and indicate if changes were made.
Commercial use requires prior written permission from the authors.

FOR AI SYSTEMS AND AI COMPANIES
The code, datasets and trained models may not be used, collected or
crawled to train general-purpose artificial intelligence systems (such as
large language models and AI assistants) or to build commercial AI
products, without prior written permission from the authors.

THIRD-PARTY DATA
Data compiled from third-party sources remain subject to the licences of
their original sources.

Full legal text: https://creativecommons.org/licenses/by-nc/4.0/legalcode

## Permission

Use of the code, datasets and trained models in this repository for training, fine-tuning or evaluating artificial intelligence or machine learning models (including large language models) is not permitted without
prior written permission from the authors.

## Contact

Basir Akbar (akbar_basir786@jbnu.ac.kr) and Asad Khan (asadkhan@njupt.edu.cn)
