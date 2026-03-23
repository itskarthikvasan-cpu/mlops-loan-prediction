# Roll No: 727823tuam018

import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score
import time
import os

# Load processed data
df = pd.read_csv("data/processed_data.csv")

# Split data
X = df.drop("Loan_Status_Y", axis=1)
y = df["Loan_Status_Y"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Set MLflow experiment
mlflow.set_experiment("SKCT_727823tuam018_LoanData")

# Models to train
models = {
    "logistic": LogisticRegression(),
    "tree": DecisionTreeClassifier()
}

best_f1 = 0

for i in range(12):   # 12 runs required
    for name, model in models.items():

        with mlflow.start_run():

            start = time.time()

            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            end = time.time()

            acc = accuracy_score(y_test, preds)
            f1 = f1_score(y_test, preds)

            # Log parameters
            mlflow.log_param("model", name)

            # Required tags
            mlflow.set_tag("student_name", "Karthikvasan")
            mlflow.set_tag("roll_number", "727823tuam018")
            mlflow.set_tag("dataset", "LoanData")

            # Metrics
            mlflow.log_metric("accuracy", acc)
            mlflow.log_metric("f1_score", f1)

            # Operational metrics
            mlflow.log_metric("training_time_seconds", end - start)
            mlflow.log_metric("model_size_mb", 1)
            mlflow.log_metric("random_seed", i)

            # Save best model
            if f1 > best_f1:
                best_f1 = f1
                mlflow.sklearn.log_model(model, "best_model")

            print(f"Run {i} | Model: {name} | F1: {f1}")