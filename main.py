import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

import pymc as pm
import arviz as az

from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import MaximumLikelihoodEstimator
from pgmpy.inference import VariableElimination
from dowhy import CausalModel
# =========================
# LOAD DATA
# =========================

df = pd.read_csv(
    "C:/Users/nppra/PycharmProjects/CausalML/data/wfhburnout.csv"
)

print(df.head())

print(df.info())

print(df.describe())

print(df.columns)


# =========================
# DROP USELESS COLUMN
# =========================

df = df.drop(columns=['user_id'])


# =========================
# ENCODING
# =========================

day_encoder = LabelEncoder()
burn_encoder = LabelEncoder()

df['day_type'] = day_encoder.fit_transform(df['day_type'])

df['burnout_risk'] = burn_encoder.fit_transform(
    df['burnout_risk']
)

print("\nDay Type Classes:")
print(day_encoder.classes_)

print("\nBurnout Classes:")
print(burn_encoder.classes_)


# =========================
# CLASSICAL ML SECTION
# =========================

X = df[[
    'work_hours',
    'screen_time_hours',
    'meetings_count',
    'breaks_taken',
    'after_hours_work',
    'sleep_hours',
    'task_completion_rate'
]]

Y = df['burnout_risk']


# =========================
# CLASS DISTRIBUTION
# =========================

print("\nBurnout Distribution:")
print(df['burnout_risk'].value_counts())


# =========================
# FEATURE SCALING
# =========================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, Y_train, Y_test = train_test_split(
    X_scaled,
    Y,
    test_size=0.2,
    random_state=42
)


# =========================
# LOGISTIC REGRESSION
# =========================

model = LogisticRegression()

model.fit(X_train, Y_train)


# =========================
# PREDICTIONS
# =========================

predictions = model.predict(X_test)

probabilities = model.predict_proba(X_test)


# =========================
# ACCURACY
# =========================

accuracy = accuracy_score(Y_test, predictions)

print("\nAccuracy:", accuracy)


# =========================
# CONFUSION MATRIX
# =========================

cm = confusion_matrix(Y_test, predictions)

print("\nConfusion Matrix:")
print(cm)


# =========================
# FEATURE COEFFICIENTS
# =========================

print("\nFeature Coefficients:")

for feature, coef in zip(X.columns, model.coef_[0]):
    print(feature, coef)


# =========================
# PROBABILITY OUTPUTS
# =========================

print("\nProbability Predictions:")
print(probabilities[:10])


# =========================
# CREATE BINARY TARGET
# =========================

# IMPORTANT:
# High burnout corresponds to encoded class 0

df['high_burnout'] = (
    df['burnout_risk'] == 0
).astype(int)

print("\nHigh Burnout Counts:")
print(df['high_burnout'].value_counts())


# =========================
# SMALL FEATURE SET
# =========================

X_small = df[[
    'work_hours',
    'sleep_hours',
    'after_hours_work',
    'task_completion_rate'
]]

y_small = df['high_burnout']


# =========================
# SCALE FEATURES
# =========================

small_scaler = StandardScaler()

X_scaled_small = small_scaler.fit_transform(X_small)


# =========================
# TRAIN TEST SPLIT
# =========================

X_train_small, X_test_small, y_train_small, y_test_small = train_test_split(
    X_scaled_small,
    y_small,
    test_size=0.2,
    random_state=42
)


# =========================
# BAYESIAN LOGISTIC REGRESSION
# =========================

with pm.Model() as bayesian_model:

    # -------------------------
    # PRIORS
    # -------------------------

    weights = pm.Normal(
        'weights',
        mu=0,
        sigma=1,
        shape=X_train_small.shape[1]
    )

    bias = pm.Normal(
        'bias',
        mu=0,
        sigma=1
    )

    # -------------------------
    # LINEAR MODEL
    # -------------------------

    logits = pm.math.dot(
        X_train_small,
        weights
    ) + bias

    # -------------------------
    # SIGMOID
    # -------------------------

    p = pm.math.sigmoid(logits)

    # -------------------------
    # LIKELIHOOD
    # -------------------------

    likelihood = pm.Bernoulli(
        'likelihood',
        p=p,
        observed=y_train_small
    )

    # -------------------------
    # MCMC SAMPLING
    # -------------------------

    trace = pm.sample(
        1000,
        tune=1000,
        chains=1,
        cores=1,
        return_inferencedata=True
    )


# =========================
# POSTERIOR SUMMARY
# =========================

summary = az.summary(trace)

print("\nPosterior Summary:")
print(summary)


# =========================
# POSTERIOR PLOTS
# =========================



# =========================
# TRACE PLOTS
# =========================

az.plot_trace(trace)

plt.show()

df['sleep_category']=pd.cut(
    df['sleep_hours'],
    bins=3,
    labels=['low','medium','high']
)
df['work_category']=pd.cut(
    df['work_hours'],
    bins=3,
    labels=['low','medium','high']
)
df['task_completion_category']=pd.cut(
    df['task_completion_rate'],
    bins=3,
    labels=['low','medium','high']
)
df['after_hours_category'] = pd.cut(
    df['after_hours_work'],
    bins=2,
    labels=['low', 'high']
)

model=DiscreteBayesianNetwork([
   ('work_category','sleep_category'),
   ('sleep_category','burnout_risk'),
    ('after_hours_category','burnout_risk'),
    ('task_completion_category','burnout_risk')
]
)
model.fit(
    df[
        [
        'work_category',
        'sleep_category',
        'after_hours_category',
        'task_completion_category',
        'burnout_risk'
        ]
    ]
)
inference=VariableElimination(model)
result = inference.query(

    variables=['burnout_risk'],

    evidence={
        'sleep_category': 'low'
    }

)
print("Burnout given low sleep")
print(result)

result2=inference.query(
    variables=['burnout_risk'],
    evidence={
        'sleep_category':'low',
        'work_category':'high'
    }
)
print("\nBurnout Probability Given Low Sleep + High Work:\n")

print(result2)
result3 = inference.query(
    variables=['burnout_risk'],
    evidence={
        'task_completion_category':'high',
        'sleep_category':'low'
    }
)
print("\nBurnout Probability Given high task completion + Less Sleep:\n ")
print(result3)

causal_df=df[
    [
        'sleep_hours',
        'work_hours',
        'high_burnout'
    ]
].copy()
model=CausalModel(
    data=causal_df,
    treatment='sleep_hours',
    outcome='high_burnout',
    common_causes=['work_hours']
)
model.view_model()
identified_estimad=model.identify_effect()
print(identified_estimad)
estimate=model.estimate_effect(
    identified_estimad,
    method_name='backdoor.linear_regression'
)
print(estimate)
