# Roll No: 727823tuam018

import pandas as pd
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

print("Roll Number: 727823tuam018")
print("Timestamp:", datetime.now())

# Load processed data
df = pd.read_csv("data/processed_data.csv")

# Split data
X = df.drop("Loan_Status_Y", axis=1)
y = df["Loan_Status_Y"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "models/model.pkl")

print("Model training completed!")