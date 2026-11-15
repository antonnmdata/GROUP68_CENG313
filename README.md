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
- `src/data.py`: SMILES processing and molecular descriptor extraction.
- `src/models.py`: Decision Tree model construction.
- `src/utils.py`: Competition weights and wMAE calculation.
- `data/`: Local competition CSV files (excluded from Git).
- `submissions/`: Kaggle submission evidence and local prediction preview.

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

6. Open `assignment1_eda_baseline.ipynb` and select **Restart Kernel and Run All Cells**.

The notebook uses the local `data/` directory when run locally and the competition input directory when run in Kaggle.

## Assignment 1 – Baseline Results

The baseline model was evaluated using a local 80/20 validation split.

- Model: Decision Tree Regressor.
- Parameters: `max_depth=5`, `min_samples_leaf=5`, `random_state=42`.
- Validation metric: Official competition weighted Mean Absolute Error (wMAE).
- Local validation wMAE: **0.036415**.

## Kaggle Late Submission

The notebook was successfully submitted to Kaggle after the competition deadline.

- Submission status: Succeeded (after deadline).
- Public score: **0.09759**.
- Private score: **0.11699**.

The Kaggle scores are reported separately from the local validation result because they use different evaluation datasets. Lower wMAE values indicate better performance.

Submission evidence: `submissions/kaggle_late_submission.png`.
