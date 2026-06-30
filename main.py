# main.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

# Step 1: Load dataset
data = pd.read_csv("sleep_data.csv")

# Step 2: Separate input (X) and output (y)
X = data.drop("SleepQuality", axis=1)
y = data["SleepQuality"]

# Step 3: Split into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Create model
model = RandomForestClassifier(n_estimators=100, random_state=42)

# Step 5: Train model
model.fit(X_train, y_train)

# Step 6: Test model
y_pred = model.predict(X_test)

# Step 7: Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("✅ Model Accuracy:", round(accuracy * 100, 2), "%")

# Step 8: Save model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model saved as model.pkl")