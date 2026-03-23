# Roll No: 727823tuam018

import pandas as pd
from datetime import datetime

print("Roll Number: 727823tuam018")
print("Timestamp:", datetime.now())

# Load dataset
df = pd.read_csv("data/loan_data.csv")

print("Dataset Shape:", df.shape)

# Fill missing values properly
for col in df.columns:
    if df[col].dtype == 'object':
        df[col].fillna(df[col].mode()[0], inplace=True)
    else:
        df[col].fillna(df[col].mean(), inplace=True)

# Convert categorical to numeric
df = pd.get_dummies(df)

# FINAL SAFETY (remove any remaining NaN)
df = df.fillna(0)

# Save processed data
df.to_csv("data/processed_data.csv", index=False)

print("Data preprocessing completed!")