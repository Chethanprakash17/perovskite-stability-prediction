# Perovskite Stability Prediction Platform ⬡

![Python](https://img.shields.io/badge/python-3.12-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Abstract
Perovskite materials are critical to next-generation solar cells, solid-state batteries, and optoelectronics. Traditional stability characterization requires computationally expensive DFT simulations and time-consuming laboratory synthesis. This platform accelerates materials discovery by replacing that bottleneck with a machine learning pipeline that predicts thermodynamic stability directly from material descriptors, enabling rapid virtual screening of candidate materials.

## Architecture

```text
[ Raw Data (Synthetic/API) ] --> [ preprocess.py ] --> [ Processed Data ]
                                       |
                                       v
                             [ train.py (ML Models) ] --> [ models/*.pkl ]
                                       |
                                       v
[ Dashboard (app.py) ] <---- [ predict.py (Inference) ] <-- [ evaluate.py ]
```

## Installation

1. Clone the repository and navigate to the project directory.
2. Create and activate a virtual environment.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Quick Start

1. **Generate Data:** `python generate_data.py` (synthetic fallback)
2. **Preprocess:** `python preprocess.py`
3. **EDA Report:** `python generate_eda.py` followed by `jupyter nbconvert --execute --to notebook --inplace notebooks/eda_report.ipynb`
4. **Train Model:** `python train.py`
5. **Evaluate Model:** `python evaluate.py`
6. **Launch Dashboard:**
   ```bash
   streamlit run app.py
   ```

## Dataset & Features

| Feature | Symbol | Physical Meaning |
|---|---|---|
| Formation Energy | ΔHf | Energy per atom (eV/atom) — primary stability indicator |
| Band Gap | Eg | Electronic gap (eV) |
| Density | ρ | Mass density (g/cm³) |
| Goldschmidt Tolerance Factor | τ | Geometric stability criterion (0.8–1.05 = stable) |
| Octahedral Factor | μ | B-site ion fit in octahedra |
| Electronegativity Difference | Δχ | A-site and B-site electronegativity delta |

## Performance Summary

| Model | F1 (Macro) | ROC AUC | Accuracy |
|---|---|---|---|
| Logistic Regression | 0.936 | 0.993 | 93.7% |
*(Note: Metrics may vary slightly based on data generation seed).*

## Project Structure

```
perovskite_stability/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── perovskite_model.pkl
│   ├── feature_scaler.pkl
│   ├── feature_config.json
│   └── evaluation_metrics.json
│
├── notebooks/
│   └── eda_report.ipynb
│
├── assets/
│   └── (evaluation plots)
│
├── dashboard/
│   └── components.py
│
├── preprocess.py
├── train.py
├── evaluate.py
├── predict.py
├── app.py
├── generate_data.py
├── generate_eda.py
├── requirements.txt
└── README.md
```

## Citations
- **Materials Project:** A core database of calculated materials properties.
- **Goldschmidt Tolerance Factor:** Goldschmidt, V. M. (1926). Die Gesetze der Krystallochemie. *Naturwissenschaften*.

## License
MIT License
