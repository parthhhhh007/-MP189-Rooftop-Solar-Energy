# G022 --- MP189: Rooftop Solar Energy (Kochi)

**Course:** SCSE3040 MLOps Mini Project  
**Group ID:** `G022`  
**Problem ID:** `MP189`  
**Faculty:** Amit Soni (Batch 62)

## Group Members & Roles

| Enrolment No. | Name | Role | Primary Responsibilities |
|---|---|---|---|
| `S24CSEU2626` | Samyak Jain | Data lead | DVC setup, seven data checks, cleaning pipeline, `findings.yaml` data section |
| `S24CSEU2079` | Parth Panwar | Model lead | Training (`v1`), MLflow tracking & `@champion` registry, holdout predictions |
| `S24CSEU2119` | Saksham Mogha | Service lead | FastAPI service (`/predict`, `/health`), Pydantic validation, pytest tests, Dockerfile |
| `S24CSEU2120` | Kartik Singh | Ops lead | GitHub Actions CI, Kubernetes manifests, JSON logging, drift (PSI) & retraining (`v2`) |

## Repository Structure

```text
├── README.md
├── requirements.txt
├── params.yaml
├── src/mp189_solar/          # Data inspection, cleaning, and pipeline code
├── tests/                    # Pytest unit and FastAPI TestClient tests
├── data/raw/                 # DVC-tracked train.csv & later.csv; holdout_features.csv
├── .dvc/                     # DVC configuration
├── app/                      # FastAPI prediction service
├── k8s/                      # Kubernetes Deployment and Service manifests
├── reports/findings.yaml     # Findings form read by the evaluation tool
├── predictions/              # Holdout predictions output
└── mlflow.db                 # MLflow tracking & model registry SQLite DB
```

## Quick Start (Data Pipeline)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run the 7 data quality checks on data/raw/train.csv
python -m mp189_solar.inspect_data

# Clean train.csv and write cleaned data to data/processed/train_clean.csv
python -m mp189_solar.clean
```
