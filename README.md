# Probabilistic and Causal Analysis of Employee Burnout

### Integrating Bayesian Machine Learning, Bayesian Networks and Causal Inference

## Overview

Employee burnout is an increasingly important concern in modern workplaces, particularly in remote and work-from-home environments. Factors such as extended working hours, excessive screen time, frequent meetings, inadequate breaks and insufficient sleep may contribute to employee stress and burnout.

This project investigates employee burnout using a combination of probabilistic machine learning and causal inference techniques.

Rather than relying exclusively on conventional predictive models, the project explores how uncertainty-aware modelling and causal analysis can provide deeper insights into workplace factors associated with burnout.

The framework combines Logistic Regression, Bayesian Logistic Regression, Bayesian Networks and causal inference to study burnout patterns and investigate relationships between employee working conditions and burnout risk.

## Research Objectives

- Analyse workplace factors associated with employee burnout.
- Develop predictive models to identify employees at risk of burnout.
- Compare conventional and Bayesian logistic regression approaches.
- Quantify predictive uncertainty using Bayesian inference.
- Investigate probabilistic dependencies between workplace variables.
- Explore potential causal relationships between employee working conditions and burnout.
- Understand how sleep duration and working hours relate to burnout risk.

## Dataset

**Work From Home Employee Burnout Dataset**

The project uses a dataset containing information about employees' work patterns, lifestyle factors and burnout indicators.

### Key Variables

| Variable | Description |
|---|---|
| Work Hours | Number of hours spent working |
| Screen Time | Daily screen exposure |
| Meetings | Frequency or duration of meetings |
| Breaks | Break patterns during working hours |
| After-Hours Work | Work performed beyond regular hours |
| Sleep Hours | Average daily sleep duration |
| Task Completion Rate | Proportion of assigned tasks completed |
| Burnout Risk | Employee burnout indicator |
| High Burnout | Binary burnout classification target |

The dataset is used to investigate relationships between workplace conditions and employee burnout.

## Methodology

### 1. Exploratory Data Analysis

Initial analysis focuses on understanding the distribution and relationships between employee working conditions.

Key activities include:

- Dataset inspection and preprocessing.
- Missing-value analysis.
- Distribution analysis of workplace variables.
- Correlation analysis.
- Burnout class distribution.
- Identification of potential predictors.

### 2. Logistic Regression

Logistic Regression is implemented as the baseline classification model.

The model estimates the probability of an employee belonging to the high-burnout category.

\[
P(Y=1|X)=\frac{1}{1+e^{-(\beta_0+\beta_1X_1+\cdots+\beta_nX_n)}}
\]

This provides a baseline for evaluating the probabilistic modelling approach.

### 3. Bayesian Logistic Regression

Bayesian Logistic Regression is implemented using PyMC.

Unlike conventional logistic regression, Bayesian modelling estimates probability distributions over model parameters rather than relying exclusively on point estimates.

The model incorporates prior distributions and updates them using observed data to obtain posterior distributions.

The posterior distribution is:

\[
P(\theta|D)=\frac{P(D|\theta)P(\theta)}{P(D)}
\]

Where:

- \(P(\theta|D)\): Posterior distribution.
- \(P(D|\theta)\): Likelihood.
- \(P(\theta)\): Prior distribution.
- \(P(D)\): Evidence.

**Implementation:**

- PyMC for probabilistic model specification.
- MCMC sampling using the NUTS sampler.
- Posterior distribution estimation.
- ArviZ for posterior diagnostics and visualization.
- Uncertainty analysis of model parameters.

### 4. Bayesian Networks

Bayesian Networks are explored to represent probabilistic dependencies between employee working conditions and burnout.

The network uses a directed acyclic graph (DAG) to represent relationships between variables.

This allows investigation of how variables such as sleep hours, work hours, screen time and breaks are probabilistically associated with burnout.

**Implementation:**

- Constructing a Bayesian Network.
- Defining relationships between variables.
- Learning or specifying network dependencies.
- Performing probabilistic inference.

Library: pgmpy.

### 5. Causal Inference

Causal inference is used to investigate whether changes in workplace-related factors may influence burnout risk.

The project explores the relationship between sleep duration and employee burnout while considering working hours as a potential confounder.

**Causal Variables:**

| Role | Variable |
|---|---|
| Treatment | Sleep Hours |
| Outcome | High Burnout |
| Confounder | Work Hours |

The causal analysis follows a backdoor-adjustment approach to estimate the Average Treatment Effect (ATE).

The DoWhy framework is used to define the causal model, estimate the effect and investigate its validity.

The estimated backdoor-adjusted ATE was approximately 0.00255 in the original analysis.

This result is treated as exploratory rather than evidence of a meaningful causal effect, particularly because the dataset contains very few high-burnout observations.

## Model Comparison

The project brings together multiple modelling approaches.

| Approach | Purpose |
|---|---|
| Logistic Regression | Baseline burnout prediction |
| Bayesian Logistic Regression | Probabilistic prediction and parameter uncertainty |
| Bayesian Networks | Probabilistic dependency modelling |
| Causal Inference | Investigating potential causal relationships |

Each approach provides a different perspective on employee burnout.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Bayesian Modelling | PyMC |
| Posterior Analysis | ArviZ |
| Bayesian Networks | pgmpy |
| Causal Inference | DoWhy |
| Development Environment | Jupyter Notebook |

## Key Findings and Limitations

The project demonstrates how conventional prediction, Bayesian inference and causal inference can be combined to study employee burnout.

An important limitation identified during the analysis was severe class imbalance.

Approximately 20 out of 1,800 observations belonged to the high-burnout category.

This imbalance creates challenges for:

- Reliable classification of high-burnout employees.
- Estimation of model parameters.
- Posterior uncertainty interpretation.
- Reliable causal effect estimation.

Consequently, the causal estimates should be interpreted cautiously and should not be treated as definitive evidence of causal relationships.

The project highlights the importance of considering data quality, class imbalance and uncertainty when analysing workplace well-being.

## Future Scope

- Investigate alternative Bayesian hierarchical models.
- Explore class-imbalance-aware probabilistic modelling.
- Improve uncertainty quantification and calibration.
- Investigate additional confounding variables.
- Explore sensitivity analysis for causal estimates.
- Extend the analysis to larger and more diverse employee datasets.
- Develop an uncertainty-aware employee burnout risk assessment framework.

## Project Structure

```text
burnout_causal_ml/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── exploratory_data_analysis.ipynb
│   ├── logistic_regression.ipynb
│   ├── bayesian_logistic_regression.ipynb
│   ├── bayesian_networks.ipynb
│   └── causal_inference.ipynb
│
├── results/
│
├── requirements.txt
│
├── README.md
│
└── LICENSE
```

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd burnout_causal_ml
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment:

```bash
# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

Install dependencies:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn pymc arviz pgmpy dowhy jupyter
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

## Research Areas

- Probabilistic Machine Learning
- Bayesian Statistics
- Bayesian Networks
- Causal Inference
- Uncertainty Quantification
- Explainable Machine Learning
- Employee Well-being Analytics

## Project Status

**Status:** Exploratory research and analysis.

The project investigates the integration of predictive modelling, Bayesian inference and causal reasoning for understanding employee burnout.

---

*The central objective is to move beyond predicting employee burnout and investigate the probabilistic and causal relationships underlying workplace well-being.*
