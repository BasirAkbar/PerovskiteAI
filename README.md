<<<<<<< HEAD
# PerovskiteAI

Datasets, data partitions, trained models and code of the PerovskiteAI platform.
=======
# PerovskiteAI – data, models and code for "PerovskiteAI"

Datasets, data partitions, trained models and code accompanying the manuscript

>>>>>>> e389dc732c15cd640aeb0c1a80ef17efbdab41d9

## Web server

https://gitlabnsclbio.jbnu.ac.kr/perovskiteai/database/ (free, no registration)

## Contents

```
PerovskiteAI/
├── README.md
<<<<<<< HEAD
├── LICENSE
├── requirements.txt              Python 3.12
=======
├── requirements.txt              main environment (Python 3.12)
├── requirements_rp_dj.txt        legacy environment for the original RP/DJ pickle (Python 3.10)
>>>>>>> e389dc732c15cd640aeb0c1a80ef17efbdab41d9
├── data/<module>/<module>_v1.0.csv
├── splits/<module>/<target>_split.csv
├── models/<module>/<target>.<pkl|pth>   plus scalers and encoder
├── scripts/
│   ├── train_<module>.py
│   ├── evaluate_<module>.py
│   ├── cross_validation.py
│   ├── predict.py
│   ├── common.py, nested_pipeline.py    shared code
<<<<<<< HEAD
│   └── model_registry.json              inputs, units and test metrics
├── examples/                     one test-set row per released model
└── checksums.txt                 SHA-256 of every file in data/, splits/ and models/
=======
│   └── model_registry.json              inputs, units and test metrics of each model
├── examples/                     one real test-set row per included model

>>>>>>> e389dc732c15cd640aeb0c1a80ef17efbdab41d9
```

## Data

<<<<<<< HEAD
| Module | Folder | Records |
|---|---|---:|
| Recombination losses | `recombination` | 2,470,491 |
| SOFC cathode | `sofc` | 2,145 |
| Lead-free double perovskite | `lead_free` | 540 |
| PCE prediction | `pce` | 1,868 |
| Composition discovery | `composition` | 248 |
| HTM structure | `htm` | 360 (HOMO 332, LUMO 300) |
| Hysteresis | `hysteresis` | 1,215 |
| Crystal structure | `crystal_structure` | 122 |
| 2D layered (RP/DJ) | `rp_dj` | 264 (104 RP, 160 DJ) |
| Low-lead Zn | `low_lead_zn` | 2,500 |

- Download the recombination dataset from
  https://gitlabnsclbio.jbnu.ac.kr/perovskiteai/static/Recombination_losses.csv and save it as
  `data/recombination/recombination_v1.0.csv`, or pass `--data PATH`.
- Class labels: 0 = band-to-band, 1 = grain boundaries, 2 = interface.
- The 18 model inputs of the recombination model are `n`, `Voc1.00`, `Jsc1.00`, `FF1.00`, `GB_tr`, `R2w`,
  `Voc0.10`, `Jsc0.10`, `FF0.10`, `Voc0.18`, `Jsc0.18`, `FF0.18`, `Voc0.32`, `Jsc0.32`, `FF0.32`,
  `Voc0.56`, `Jsc0.56` and `FF0.56`.
- The column frac_recLan is part of the dataset but is not a model input.
=======

| Module | Folder | Records  | Preprocessed Dataset(after cleaning) |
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


- The recombination dataset exceeds 100 MB even when compressed losslessly. Download it from
  https://gitlabnsclbio.jbnu.ac.kr/perovskiteai/static/Recombination_losses.csv and save it as
  `data/recombination/recombination_v1.0.csv`, or pass `--data PATH`. Labels: 0 = band-to-band,
  1 = grain boundaries, 2 = interface. The 18 model inputs 
- The lead-free dataset holds the 116 descriptors used by the models.
>>>>>>> e389dc732c15cd640aeb0c1a80ef17efbdab41d9

## Data partitions

Each split file lists `row_index` (0-based row of the dataset), `set` and, where used for
group-based cross-validation, `group`.

| Module | Train / test | Method | Seed | CV grouping |
|---|---|---|---|---|
| recombination | 1,667,581 + 185,287 val / 617,623 | predefined 75/25; 10% stratified validation | 42 (validation) | k-means clusters |
| sofc | 1,549 + 274 val / 322 | random 85/15; final fit on train + val | 42 | A-site element |
| lead_free | 459 / 81 | random 85/15 | 42 | B(III) element |
| pce | 1,494 / 374 | random 80/20 | 4156 | publication |
| composition | 210 / 38 | random 85/15 | 42 | publication |
| htm | 282/50 (HOMO), 255/45 (LUMO), 306/54 (others) | group split by canonical SMILES, 15% | 42 | Bemis–Murcko scaffold |
| hysteresis | 972 / 243 | 80/20, stratified by target quintile | 33 | publication (DOI) |
| crystal_structure | 98 / 24 | predefined order of the dataset | – | B-site element |
| rp_dj | 211 / 53 | stratified 80/20 | 42 | spacer cation |
| low_lead_zn | 2,000 / 500 | random 80/20 | 42 | k-means parameter cluster |

No split file is provided for RP/DJ; train_rp_dj.py creates a stratified 80/20 split (seed 42).

## Models in this release

| Module | Target | Algorithm | File |
|---|---|---|---|
| recombination | recombination_type | Transformer | `models/recombination/recombination_type.pth` |
| sofc | bandgap | Extra Trees | `models/sofc/bandgap.pkl` |
| sofc | charge_transfer_gap | Extra Trees | `models/sofc/charge_transfer_gap.pkl` |
| sofc | energy_above_hull | Stacking | `models/sofc/energy_above_hull.pkl` |
| sofc | formation_energy | SVR | `models/sofc/formation_energy.pkl` |
| lead_free | bandgap | Stacking | `models/lead_free/bandgap.pkl` |
| pce | pce | Random Forest | `models/pce/pce.pkl` |
| hysteresis | hysteresis_index | Random Forest | `models/hysteresis/hysteresis_index.pkl` |

## Models available through the web server

| Module | Target |
|---|---|
| sofc | o_p_band_center |
| pce | bandgap |
| lead_free | formation_energy |
| crystal_structure | lattice_constant |
| composition | bandgap, voc, jsc |
| htm | homo, lumo, voc, jsc, ff, pce |
| low_lead_zn | pce, voc, jsc, ff |
| rp_dj | phase |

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

<<<<<<< HEAD
Stacking models and the Transformer are slow; `--max-folds 1` gives a quick check.

=======
>>>>>>> e389dc732c15cd640aeb0c1a80ef17efbdab41d9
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

<<<<<<< HEAD
## Licence

Code: MIT licence (see LICENSE). Datasets and trained models: CC BY 4.0. Data compiled from
third-party sources remain subject to the licences of their original sources.
=======
These models remain available through the [web server](https://gitlabnsclbio.jbnu.ac.kr/perovskiteai/).
>>>>>>> e389dc732c15cd640aeb0c1a80ef17efbdab41d9

## Contact

Basir Akbar (akbar_basir786@jbnu.ac.kr) and Asad Khan (asadkhan@njupt.edu.cn) 
