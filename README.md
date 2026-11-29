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

## Project Status

Work in progress.