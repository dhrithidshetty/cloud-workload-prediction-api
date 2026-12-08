# Cloud Workload Prediction API

A Dockerized FastAPI service that predicts CPU utilization and reports a
historical memory baseline for cloud jobs. The service runs on Azure Container
Apps.

[Try the live API](https://cloud-workload-api.grayflower-2175be0f.centralindia.azurecontainerapps.io/docs)

## Results

Models were selected on 710 chronological validation jobs after fitting on
2,137 jobs. The final evaluation used 713 later jobs. Two jobs were excluded
from fitting or validation because their outcomes were unavailable at the
corresponding cutoff.

| Target | Model | Test MAE (pp) | Test RMSE (pp) | Test R² |
|---|---|---:|---:|---:|
| CPU | Random Forest | 0.8812 | 2.3831 | 0.9835 |
| CPU | Historical mean | 14.9646 | 18.5734 | -0.0040 |
| Memory | Historical mean | 3.7521 | 4.3046 | -0.0098 |

The CPU model reduced test MAE from **14.9646 to 0.8812 percentage points**.
For memory, Ridge and Random Forest both had higher validation MAE than the
historical mean, so the API serves a baseline of **92.5957%**. The API's memory
range gives the 5th and 95th percentiles of the fitting jobs.

[Validation results](results/p5_validation_results.csv) ·
[Final test results](results/p11_final_test_results.csv)

## Run the demo locally

Use Python 3.12 and run these commands from the repository root.

```bash
python -m pip install -r tests/requirements-test.txt
python -m pytest tests -q
python ci_demo_bundle.py --output models/workload_bundle.joblib
docker build -t cloud-workload-api:demo .
docker run --rm -p 127.0.0.1:8000:8000 cloud-workload-api:demo
```

Open `http://127.0.0.1:8000/docs`. The demo bundle uses synthetic data. Its
predictions and example metrics are separate from the workload results above.

## Reproduce the workload evaluation

Place the original `cloud_workload_dataset.csv` in the repository root. The
raw data and trained bundle are kept outside version control.

```bash
python p2.py
python p4.py
python p5.py
python p11.py
python p12.py
```

## CI and deployment

GitHub Actions runs the API regression tests, builds the Docker image with a
synthetic bundle, and smoke-tests `/health` and `/predict`. The evaluated
workload image was pushed to Azure Container Registry, deployed by digest to
Azure Container Apps, and verified against the live endpoint.

## Original project scripts

- `p1.py` and `p3.py` cover dataset inspection and exploratory plots.
- `p6.py` and `p7.py` contain the original XGBoost and LSTM experiments.
- `p8.py` compares the original experiments, and `p9.py` is the original command-line predictor.
- For the evaluation used by the Azure API, follow the commands in
  **Reproduce the workload evaluation**. The original scripts use the
  `C:\CCDL` layout and earlier experiment outputs.
