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
├── dvc.yaml
├── Dockerfile
├── .github/workflows/ci.yml  # GitHub Actions CI pipeline
├── src/mp189_solar/          # Data checks, cleaning, training, monitoring, prediction
├── tests/                    # Pytest unit and FastAPI TestClient tests
├── data/raw/                 # DVC-tracked train.csv & later.csv; holdout_features.csv
├── .dvc/                     # DVC configuration
├── app/                      # FastAPI prediction service & JSON logging
├── k8s/                      # Kubernetes Deployment and Service manifests
├── reports/findings.yaml     # Findings form read by the evaluation tool
├── predictions/              # Holdout predictions output
└── mlflow.db                 # MLflow tracking & model registry SQLite DB
```

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Data quality checks & cleaning (requires data/raw/train.csv & data/raw/later.csv)
python -m mp189_solar.inspect_data
python -m mp189_solar.clean

# 2. Train v1 models, log to MLflow, register best as @champion, update findings.yaml
python -m mp189_solar.train

# 3. Compute PSI drift, group MAE, retrain v2, evaluate promotion gate, update findings.yaml
python -m mp189_solar.monitor

# 4. Generate holdout predictions with the @champion model
python -m mp189_solar.predict

# Or run the full pipeline in one command:
python -m mp189_solar.pipeline
```

## FastAPI Service & Docker

```bash
# Run FastAPI locally
PYTHONPATH=src:. uvicorn app.main:app --host 0.0.0.0 --port 8000

# Build and run Docker container
docker build -t mp189-solar-api:latest .
docker run -p 8000:8000 -v $(pwd)/mlflow.db:/app/mlflow.db -v $(pwd)/mlruns:/app/mlruns mp189-solar-api:latest

# Apply Kubernetes manifests
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml

# Run full test suite
pytest -v
```
