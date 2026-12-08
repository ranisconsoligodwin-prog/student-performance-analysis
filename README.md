# Student Performance Analysis & Prediction

A Streamlit application that estimates a student's final Mathematics grade using a Random Forest regressor and the UCI Student Performance dataset.

## Features

- Predicts the final grade (`G3`, on a 0–20 scale).
- Uses dataset-backed categories and numeric ranges.
- Presents readable labels and requires all applicable inputs.
- Collects whether the student passed all previous grades. If not, it asks for the failed class level and number of failures.
- Uses the failure count in prediction. The failed class level is recorded for context only because the training dataset does not identify which class level was failed.

## Project files

```text
app.py
requirements.txt
requirements-notebook.txt
data/
  student-mat.csv
models/
  student_performance_history_bundle.pkl
notebook/
  01_data_exploration.ipynb
```

The app loads data and the model relative to `app.py`; keep both files at the paths shown above. The current model bundle contains the Random Forest and its 34 expected encoded feature names. Older model bundles in `models/` are not used by the app.

## Dataset

The app uses the Mathematics-course file `data/student-mat.csv` from the UCI Student Performance dataset. It contains 395 student records and 33 columns, including `G3`, the final-grade target.

The dataset includes `failures`, a count of past class failures, but it does not contain the class level at which a failure occurred. In the app, selecting **Yes** for “Passed in All Grades?” supplies zero previous failures. Selecting **No** requires a failure count supported by the training data (1–3). The class level is collected as additional context and is not a model feature.

Dataset source: [UCI Machine Learning Repository – Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance). Please retain appropriate attribution and verify applicable dataset terms when redistributing it.

## Model and limitations

- Model: `RandomForestRegressor`, 200 trees, `random_state=42`.
- Target: `G3`, the final Mathematics grade.
- The model is trained on a small, historical dataset; predictions are estimates and are not guarantees.
- A held-out 20% validation split with `random_state=42` produced MAE ≈ 3.05 grade points and R² ≈ 0.29. Results may vary with different splits and should be interpreted cautiously.
- The model has no training data for the failed class level, so that field does not influence predictions.

## Run locally

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Streamlit prints a local URL (usually `http://localhost:8501`) when the app starts.

To run the exploratory notebook as well:

```powershell
python -m pip install -r requirements-notebook.txt
```

## Deploy to Streamlit Community Cloud

1. Push the project to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository and select the intended branch.
3. Set the main file path to `app.py`.
4. Deploy. Community Cloud installs the app dependencies from `requirements.txt`.

The repository must include `data/student-mat.csv` and `models/student_performance_history_bundle.pkl`. Do not commit `.venv/`, Python caches, notebook checkpoints, or credentials.