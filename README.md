# Data Science & AI/ML Portfolio

A growing collection of projects in data science and machine learning, focused on analytical problem-solving, experimentation, model evaluation, and data-driven decision making.

## About Me

Geophysical Engineering graduate with experience in technical analysis, fieldwork, and commercial banking. Currently developing practical skills in Data Science and AI/ML, with interests in predictive modeling and applied AI.

My long-term career goal is to become an **AI Engineer**, building a strong foundation through Data Science and Machine Learning.

## Technical Skills

- **Programming & Data Analysis:** Python, SQL, Pandas, NumPy
- **Data Science:** Exploratory Data Analysis (EDA), data cleaning, data visualization, hypothesis testing & statistical validation
- **Machine Learning:** Regression, classification, regularized linear models (Ridge, Lasso), feature engineering, preprocessing pipelines, model evaluation & quality gates
- **Libraries & Tools:** Scikit-learn, SciPy, XGBoost, Joblib, Matplotlib, Seaborn, Jupyter Notebook, PyYAML, Git
- **MLOps & Deployment:** MLflow (Tracking & Model Registry), FastAPI, Uvicorn, Pydantic v2, Docker & Docker Compose, Prometheus, Grafana, Structured JSON Logging, Statistical Drift Monitoring (PSI, KS, Chi-Square, BH-FDR), pytest

## Featured Projects

### [01. Housing Value Prediction with Regularized Regression](./01-housing-value-regression/)

**Regression · Ridge & LASSO · Feature Selection · Model Evaluation**

An experimental study of housing-value prediction using Ridge, LASSO, and Multiple Linear Regression. The project examines whether feature selection and treatment of an apparent upper boundary in the target affect predictive performance.

**Key questions**
- Does removing a highly correlated feature improve prediction?
- How does excluding observations at the apparent target boundary affect model performance and target coverage?
- Does regularization provide a meaningful advantage over ordinary multiple linear regression?

**Project deliverables**
- [Project documentation](./01-housing-value-regression/README.md)
- [Jupyter Notebook](./01-housing-value-regression/01-housing-value-regression-notebook.ipynb)
- [Presentation (PDF)](./01-housing-value-regression/01-housing-value-regression-presentation.pdf)

[Explore the project →](./01-housing-value-regression/)

### [02. House Price Prediction — End-to-End MLOps Pipeline](./02-house-price-mlops/)

**MLOps · FastAPI · MLflow · Docker · Monitoring & Drift**

An independent end-to-end MLOps case study on the Ames Housing dataset (`1,460` labeled properties, `79` raw features — separate from the Boston Housing analysis above). The project turns a sparse `Lasso` regression pipeline into a containerized serving system with automated quality gates, alias-based model lifecycle management, live observability, and statistical drift detection (Holdout Test MAE `$14,588.88`, `R² = 0.9081`, `126 / 251` active features, `34 / 34` tests passed).

**Key questions**
- Why does sparse L1 regularization (`Lasso`) generalize better than tree ensembles on a compact tabular dataset (`1,022` training rows) with `250–251` encoded features?
- How can automated quality gates block underperforming models from the Registry while enabling zero-restart promotion and rollback via MLflow aliases?
- How should real-time serving observability (Prometheus, Grafana, structured JSON logs) be separated from offline statistical drift tests (`PSI`, `KS`, `Chi-Square`, `BH-FDR`) without sacrificing latency?

**Project deliverables**
- [Project documentation](./02-house-price-mlops/README.md)
- [Research & experimentation notebook](./02-house-price-mlops/notebooks/01_research_and_experimentation.ipynb)
- [Modular pipeline validation notebook](./02-house-price-mlops/notebooks/02_modular_pipeline_validation.ipynb)
- [Docker Compose stack (MLflow, FastAPI, Prometheus, Grafana)](./02-house-price-mlops/docker-compose.yml)
- [3-way statistical drift report](./02-house-price-mlops/reports/drift/drift_comparison_summary.md)

[Explore the project →](./02-house-price-mlops/)

## More Projects

More projects in data analytics, machine learning, and applied AI will be added as the portfolio grows.

## Contact

- **LinkedIn:** [linkedin.com/in/alwanmr](https://www.linkedin.com/in/alwanmr)
- **Email:** alwanrasyid21@gmail.com
- **GitHub:** [@alwanmr](https://github.com/alwanmr)
