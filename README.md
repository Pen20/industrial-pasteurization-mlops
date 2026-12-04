# Industrial Pasteurization MLOps

An end-to-end machine learning and MLOps project for industrial pasteurization process monitoring using multivariate sensor measurements.

## Project Overview

The objective is to develop a reproducible machine learning system capable of identifying operational states in a pasteurization process.

The project covers the machine learning lifecycle, from data validation and exploratory analysis to model training, experiment tracking, prediction serving, containerization, continuous integration and cloud deployment.

## Machine Learning Task

Multiclass classification of six operational states:

- Idle
- Fill
- HeatUp
- Hold
- Cool
- Discharge

## Dataset

The project uses a published synthetic pasteurization dataset containing 3,148,962 observations across 1,000 production batches.

Dataset source: https://doi.org/10.5281/zenodo.17412725

The first CSV file is used for model development, while the second is reserved for production simulation.

| Partition | Batches | Observations |
|---|---:|---:|
| Training | 349 | 1,099,113 |
| Validation | 75 | 236,378 |
| Testing | 75 | 236,077 |

Batch 500 is excluded because it spans both source files.

Raw and processed datasets are not included in the repository.

## Project Structure

```text
industrial-pasteurization-mlops/
├── configs/
│   └── features.json
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
│   ├── 01_data_quality_validation.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   └── 03_data_preparation.ipynb
├── .gitignore
├── requirements.txt
└── README.md
```

## Technology Stack

- Python
- NumPy
- pandas
- Matplotlib
- Seaborn
- scikit-learn
- Apache Parquet
- JupyterLab

Planned integrations:

- MLflow
- FastAPI
- Streamlit
- Docker and Docker Compose
- GitHub Actions
- Amazon Web Services (AWS)

## Getting Started

Create and activate a Python environment:

```bash
conda create -n pasteurization-mlops python=3.12 -y
conda activate pasteurization-mlops
pip install -r requirements.txt
```

Download the two source CSV files from the dataset repository and place them in:

```text
data/raw/synthetic/
```

Launch JupyterLab:

```bash
jupyter lab
```

Execute the notebooks in numerical order.

## Development Roadmap

- [x] Data acquisition
- [x] Data quality validation
- [x] Exploratory data analysis
- [x] Data preparation and feature engineering
- [ ] Model training and comparison
- [ ] MLflow experiment tracking and model registration
- [ ] Prediction serving with FastAPI
- [ ] Streamlit monitoring dashboard
- [ ] Automated testing
- [ ] Docker containerization
- [ ] GitHub Actions CI/CD
- [ ] AWS deployment
- [ ] Production monitoring and incremental learning

## Limitations

The current dataset is synthetic. Experimental results should not be interpreted as evidence of performance in a real industrial environment.

## Author

Motognon Wastalas d'Assise Dogbalou

- Portfolio: https://portfolio-motognon.mathcyx.com/
- Website: https://mathcyx.com/

## Cloud Deployment — AWS EC2

The application has been successfully deployed on an AWS EC2
t3.small instance using Docker Compose.

The cloud environment includes:

- MLflow Tracking Server and Model Registry.
- FastAPI prediction service.
- Streamlit production monitoring dashboard.
- Simulated production sensor data.
- Restricted access through SSH tunneling.

### Cloud Validation Results

| Metric | Result |
|---|---:|
| Deployed model | Random Forest |
| Registered model version | 1 |
| Model alias | champion |
| Observations processed | 100 |
| Correct predictions | 100 |
| Functional test accuracy | 100% |
| Mean HTTP latency | 56.94 ms |

The cloud functional test was performed on the first 100
observations of production batch 501, all belonging to the Idle
state. These results validate the inference pipeline rather than
the overall predictive performance of the model.

### Project Status

- [x] Data acquisition and validation
- [x] Exploratory data analysis
- [x] Data preparation
- [x] Model training and evaluation
- [x] Experiment tracking and model registration
- [x] Prediction serving
- [x] Production data simulation
- [x] Interactive monitoring dashboard
- [x] Automated testing
- [x] Docker containerization
- [x] Continuous integration
- [x] Continuous delivery to GitHub Container Registry
- [x] AWS EC2 deployment
- [x] Cloud functional validation
- [ ] Public HTTPS endpoint
- [ ] Automated cloud deployment
- [ ] Infrastructure as Code with Terraform
- [ ] Kubernetes orchestration
- [ ] Automated data and model drift detection
- [ ] Load and scalability testing

The current cloud deployment is accessible through a private SSH
tunnel. Public access and automated cloud deployment are planned
for a future release.

## Lecture Materials

Teaching resources prepared for **440MI – Data-Driven Systems Engineering**, University of Trieste, December 4, 2026.

| Resource | Description |
|---|---|
| [Lecture Slides](lecture/slides/440MI_live_lecture.pdf) | Model deployment, prediction serving and MLOps good practices |
| [Docker and CI/CD Notes](lecture/notes/docker-ci-cd-notes/docker_ci_cd.md) | Detailed explanations, architecture diagrams, code examples and CI/CD workflows |


## Implementation and Deployment Evidence

The following screenshots document the implementation,
validation, and cloud deployment of the MLOps system.

### Model Training and Evaluation

Comparison of Random Forest, Logistic Regression, and
SGDClassifier in terms of predictive performance and
computational efficiency.

![Model comparison](docs/images/model-comparison.png)

![Validation results](docs/images/model-validation-results.png)

### MLflow Experiment Tracking

Training experiments, model evaluation, and experiment history.

![MLflow experiments](docs/images/mlflow-experiments.png)

### MLflow Model Registry

The selected Random Forest model is registered as version 1
with the champion alias.

![MLflow Model Registry](docs/images/mlflow-model-registry.png)

### Prediction Serving with FastAPI

Interactive API documentation supporting individual predictions,
batch predictions, health checks, and model metadata.

![FastAPI documentation](docs/images/fastapi-serving.png)

### Continuous Integration and Delivery

GitHub Actions automates Python unit testing, Docker image
construction, validation, and publication to GitHub Container
Registry.

![CI/CD pipeline](docs/images/github-actions-pipeline.png)

The workflow history demonstrates both successful and failed
executions during the development process.

![GitHub Actions history](docs/images/github-actions-history.png)

### Cloud Deployment on AWS EC2

The application was deployed on an AWS EC2 instance using
Docker and Docker Compose.

![AWS EC2 deployment](docs/images/aws-deployment.png)

The current implementation supports continuous integration
and continuous delivery. Cloud deployment is performed
manually through SSH.

The application uses synthetic industrial sensor data and
is intended for educational and engineering demonstration
purposes rather than validated industrial production use.

