# GROUP68_CENG313

## Course

CENG313 – Introduction to Data Science

## Group Members

- **Antón Núñez Molanes**
  - Student ID: 26118080901

## Kaggle Competition

**NeurIPS – Open Polymer Prediction 2025**

https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025

## Assignment 1 – Exploratory Data Analysis and Baseline

This assignment explores the polymer dataset, analyzes the five target properties, extracts molecular descriptors from SMILES representations and evaluates a Decision Tree baseline model.

## Project Structure

- `assignment1_eda_baseline.ipynb`: Main notebook containing the EDA, preprocessing, baseline training and evaluation.
- `assignment2_solution.ipynb`: Improved solution: feature engineering, model comparison, blending and error analysis.
- `src/data.py`: SMILES processing, molecular descriptors, backbone features and fingerprints.
- `src/models.py`: Decision Tree baseline, improved models, cross-validation and blending.
- `src/utils.py`: Competition weights, wMAE calculation, error summaries and submission file.
- `data/`: Local competition CSV files (excluded from Git).
- `submissions/`: Kaggle submission evidence, local prediction preview and `kaggle_submission.ipynb` (single-file version of the final solution for Kaggle).

## Dataset

Download the competition data from:

https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/data

Place the following files inside the project's `data/` directory:

- `train.csv`
- `test.csv`
- `sample_submission.csv`

The dataset files are not included in this repository.

## Installation and Execution

1. Clone the repository and enter its directory.
2. Create a virtual environment:

   `python3 -m venv .venv`

3. Activate it:

   `source .venv/bin/activate`

4. Install the required libraries:

   `pip install -r requirements.txt`

5. Start JupyterLab:

   `jupyter lab`

6. Open `assignment1_eda_baseline.ipynb` or `assignment2_solution.ipynb` and select **Restart Kernel and Run All Cells**. The second one takes about 5 minutes on two CPU cores.

The Assignment 1 notebook uses the local `data/` directory when run locally and the competition input directory when run in Kaggle.

## Assignment 1 – Baseline Results

The baseline model was evaluated using a local 80/20 validation split.

- Model: Decision Tree Regressor.
- Parameters: `max_depth=5`, `min_samples_leaf=5`, `random_state=42`.
- Validation metric: Official competition weighted Mean Absolute Error (wMAE).
- Local validation wMAE: **0.036415**.

## Assignment 1 – Kaggle Late Submission

The notebook was successfully submitted to Kaggle after the competition deadline.

- Submission status: Succeeded (after deadline).
- Public score: **0.09759**.
- Private score: **0.11699**.

The Kaggle scores are reported separately from the local validation result because they use different evaluation datasets. Lower wMAE values indicate better performance.

Submission evidence: `submissions/kaggle_late_submission.png`.

## Assignment 2 – Improved Solution

- Features: 217 RDKit descriptors, 8 backbone features and a Morgan count fingerprint.
- Models: LightGBM, SVR and ExtraTrees, blended with separate weights per target.
- Model selection: grouped 5-fold cross-validation on the training split only.

| Same 80/20 hold-out split | Assignment 1 | Assignment 2 |
|---|---|---|
| Official wMAE | 0.036415 | **0.020057** |
| Balanced score (mean weighted MAE per target) | 0.0786 | **0.0488** |

### Assignment 2 – Kaggle Late Submission

| Kaggle score (lower is better) | Assignment 1 | Assignment 2 | Change |
|---|---|---|---|
| Public | 0.09759 | **0.06749** | −31 % |
| Private | 0.11699 | **0.09370** | −20 % |

- Submission status: Succeeded (after deadline).
- Notebook: `submissions/kaggle_submission.ipynb`. Kaggle has no RDKit and runs submissions offline, so the notebook installs it from a dataset containing the `rdkit==2025.3.6` wheel.
- Submission evidence: `submissions/kaggle_late_submission_a2.png`.
