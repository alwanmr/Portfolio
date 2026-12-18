# Data Science & AI/ML Portfolio

A growing collection of projects in data science and machine learning, focused on analytical problem-solving, experimentation, model evaluation, and data-driven decision making.

## About Me

Geophysical Engineering graduate with experience in technical analysis, fieldwork, and commercial banking. Currently developing practical skills in Data Science and AI/ML, with interests in predictive modeling and applied AI.

My long-term career goal is to become an **AI Engineer**, building a strong foundation through Data Science and Machine Learning.

## Technical Skills

- **Programming & Data Analysis:** Python, SQL, Pandas
- **Data Science:** Exploratory Data Analysis (EDA), data cleaning, data visualization
- **Machine Learning:** Regression, classification, feature engineering, model evaluation
- **Libraries & Tools:** Scikit-learn, Jupyter Notebook
- **MLOps & Deployment:** MLflow (Tracking & Model Registry), FastAPI, Pydantic, Docker & Docker Compose, Prometheus, Grafana, Structured JSON Logging, Statistical Drift Monitoring (PSI, KS, Chi-Square, BH-FDR), pytest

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

### [02. House Price Prediction — End-to-End MLOps Pipeline](./02-house-price-prediction/)

An independent production-style MLOps case study on the **Ames Housing** dataset (`1,460` labeled properties, `79` raw features — separate from the Boston Housing analysis above). Demonstrates how a leak-free `Lasso` pipeline moves from exploration into a monitored, containerized serving stack.

* **Stack:** `Python 3.11` · `scikit-learn` · `MLflow` · `FastAPI` · `Docker Compose` · `Prometheus` · `Grafana` · `pytest`
* **Highlights:** Quality-gate enforcement (`QG-01`–`QG-05`), Registry alias routing (`@champion` / `@challenger` / `@previous`), zero-restart token-protected hot-reload, structured JSON logging, 14-panel Grafana dashboard, and 3-way statistical drift detection (`PSI`, `KS`, `Chi-Square`, `BH-FDR`) with CI exit codes.
* **Verified Results:** Holdout Test MAE **`$14,588.88`** (RMSE **`$26,442.07`**, R² **`0.9081`**, MAPE **`7.96%`**) · **`34 / 34`** automated tests passed · **`10 / 10`** synthetic drift shifts caught (`6 / 6` controls clean).
* **Project Link:** [View repository (`02-house-price-mlops/`)](./02-house-price-mlops/)

## More Projects

More projects in data analytics, machine learning, and applied AI will be added as the portfolio grows.

## Contact

- **LinkedIn:** [linkedin.com/in/alwanmr](https://www.linkedin.com/in/alwanmr)
- **Email:** alwanrasyid21@gmail.com
- **GitHub:** [@alwanmr](https://github.com/alwanmr)
