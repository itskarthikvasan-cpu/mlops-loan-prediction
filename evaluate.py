# Roll No: 727823tuam018

import pandas as pd
from datetime import datetime
import joblib
from sklearn.metrics import accuracy_score, f1_score

print("Roll Number: 727823tuam018")
print("Timestamp:", datetime.now())

# Load data
df = pd.read_csv("data/processed_data.csv")

X = df.drop("Loan_Status_Y", axis=1)
y = df["Loan_Status_Y"]

# Load model
model = joblib.load("models/model.pkl")

# Predictions
preds = model.predict(X)

# Metrics
acc = accuracy_score(y, preds)
f1 = f1_score(y, preds)

print("Accuracy:", acc)
print("F1 Score:", f1)