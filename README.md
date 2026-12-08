# NexML Studio

**A Streamlit dashboard for training and comparing tree ensembles on Sri Lankan IT job data.**

NexML Studio is a machine-learning web app for classical tabular modeling. Load the bundled Sri Lanka IT jobs dataset or upload your own CSV/Excel file, choose a target, and train **Random Forest**, **XGBoost**, **LightGBM**, or **CatBoost** for classification or regression. The dashboard reports hold-out metrics, feature importance, a live what-if prediction, and a four-model benchmark.

Built by [Arosh Wijesinghe](https://github.com/aroshwijesinghe), an AI undergraduate at the University of Moratuwa, Sri Lanka.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-2E6E9E)
![LightGBM](https://img.shields.io/badge/LightGBM-4.0+-9B59B6)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2+-FFCC00)
![Plotly](https://img.shields.io/badge/Plotly-5.18+-3F4F75?logo=plotly&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22C55E)

## What it does

The app is aimed at one concrete problem: estimating seniority and monthly pay for IT roles in Sri Lanka, then letting you swap the algorithm and the inputs. The same training path works on any uploaded table with a chosen target column.

A five-step cleaner turns the raw Kaggle export into one row per seniority tier. From the sidebar you pick the target, the features, classification or regression, the test-split size, and tree hyperparameters. The fit is cached for that algorithm, target, feature set, split, and hyperparameter set, and every tab reads the same result.

## Key features

- **Four ensembles** on one split: Random Forest, XGBoost, LightGBM, and CatBoost, each as a classifier or a regressor.
- **Your table or the bundled one.** Upload `.csv`, `.xlsx`, or `.xls`, or use the cleaned Sri Lanka IT jobs file that ships in `data/`.
- **Hold-out evaluation** with feature importance, a confusion heatmap for classification, and an actual-vs-predicted scatter for regression.
- **What-if simulator** that encodes the inputs the same way as training and runs the active model.
- **Benchmark view** that fits all four models and compares the primary score with training time.
- **Cleaning summary and explorer.** See how the raw file was expanded, download the cleaned CSV, and filter rows by domain and years of experience.
- **Light glassmorphism and soft neumorphism.** Frosted cards, embossed pills, and an indigo–cyan palette (`#6955F5`, `#4DA3FF`, `#35C5D8`) on a light canvas.

## Tech stack

| Layer | Libraries |
| --- | --- |
| App | Streamlit (`app.py`) |
| Models | scikit-learn, XGBoost, LightGBM, CatBoost |
| Data | pandas, NumPy, openpyxl (Excel uploads) |
| Charts | Plotly |

Minimum versions are listed in `requirements.txt`. `kagglehub` is included so `load_sl_it_jobs_dataset(as_raw=True)` can download the Kaggle file when the raw CSV is absent.

## Dataset

Source: [Sri Lanka IT Jobs Dataset](https://www.kaggle.com/datasets/miyurusanjana/sl-it-jobs-dataset) by `miyurusanjana` on Kaggle. The raw and cleaned files already live in `data/`, so a local clone is enough to launch the app.

| File | Contents |
| --- | --- |
| `data/sri_lanka_it_jobs_dataset.csv` | 209 raw roles, 5 text columns (role, soft skills, tech stack, experience, salary range) |
| `data/sl_it_jobs_cleaned.csv` | 525 rows, 17 columns, 0 empty cells — this is what the app loads |
| `data/sl_it_jobs_processed.csv` | Earlier 12-column export. The dashboard reads `sl_it_jobs_cleaned.csv` |

`clean_dataset.py` builds the 525-row table:

1. Split cells that pack several seniority tiers into one row per tier (salary levels are `|`-separated; experience levels are comma-separated).
2. Parse LKR salary text into `Min_Salary_LKR`, `Max_Salary_LKR`, and the midpoint `Salary_LKR`.
3. Map experience text such as `0-2` or `6+` to numeric `Experience_Years`.
4. Label `Job_Level` (`Internship`, `Entry Level`, `Mid Level`, `Senior Level`) and `Salary_Bracket` (`1. Intern (<50k)`, `2. Entry (50k-150k)`, `3. Mid (150k-300k)`, `4. Senior (300k-500k)`, `5. Lead/Executive (>500k)`).
5. Add `Domain` (software engineering, data science and AI, cloud and DevOps, cybersecurity, QA, UI/UX, management and architecture), skill counts, and binary flags for Python, JavaScript, Java, SQL, cloud, AI/ML, and Docker/Kubernetes.

The sidebar opens on `Salary_Bracket` with classification selected. Choose `Salary_LKR` for regression (monthly salary in LKR) or `Job_Level` for another classification target. Every other column starts out selected as a feature. `Min_Salary_LKR`, `Max_Salary_LKR`, and `Salary_LKR` determine `Salary_Bracket` and each other, so remove the salary columns when you want the model to use role, domain, level, experience, and skills.

## Models and metrics

`model_trainer.py` fits the selected model with `random_state=42` and scores it on the hold-out split from `data_utils.preprocess_data`. Classification splits are stratified when every class has at least two rows. Categorical columns are label-encoded; numeric missing values use the column median.

Scores come from the hold-out split of the run you configure. Each run computes:

| Task | Reported metrics |
| --- | --- |
| Classification | Accuracy, weighted precision, weighted recall, weighted F1, ROC-AUC when class probabilities are available, confusion matrix |
| Regression | R², RMSE, MAE, MAPE |
| Both | Training time and feature importance |

Random Forest uses the tree count and max depth from the sidebar. XGBoost, LightGBM, and CatBoost also use the learning rate. The benchmark tab ranks models by accuracy (classification) or R² (regression) and names the shortest training time.

`python test_pipeline.py` loads the cleaned table and fits all four algorithms for `Salary_Bracket` and `Salary_LKR`, printing the accuracy or R² from that run.

## Getting started

### Prerequisites

Python 3.10 or newer.

### Run the dashboard

```bash
git clone https://github.com/aroshwijesinghe/ml_dashborad.git
cd ml_dashborad
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

On Windows, activate the environment with `.venv\Scripts\activate`. Streamlit serves the app at [http://localhost:8501](http://localhost:8501).

### Check the training pipeline

```bash
python test_pipeline.py
```

### Rebuild the cleaned CSV

```bash
python clean_dataset.py
```

This reads `data/sri_lanka_it_jobs_dataset.csv` and writes `data/sl_it_jobs_cleaned.csv`.

## Project structure

```
ml_dashborad/
├── app.py                 # Streamlit dashboard (glassmorphism + neumorphism UI)
├── model_trainer.py       # Random Forest, XGBoost, LightGBM, and CatBoost training
├── data_utils.py          # Dataset loading, encoding, and train/test split
├── clean_dataset.py       # Raw 209-row file → 525-row modeling table
├── test_pipeline.py       # Fits all four models for classification and regression
├── requirements.txt
├── LICENSE
└── data/
    ├── sri_lanka_it_jobs_dataset.csv
    ├── sl_it_jobs_cleaned.csv
    └── sl_it_jobs_processed.csv
```

## License

This project is licensed under the MIT License. Copyright (c) 2026 Arosh Wijesinghe. See [LICENSE](LICENSE).

## Acknowledgements

- Sri Lanka IT jobs data: [miyurusanjana/sl-it-jobs-dataset](https://www.kaggle.com/datasets/miyurusanjana/sl-it-jobs-dataset) on Kaggle.
