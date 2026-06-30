# predict.py

import pickle

# Step 1: Load saved model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

print("🔮 Sleep Quality Predictor")
print("----------------------------")

# Step 2: Take user input
sleep_duration = float(input("Enter Sleep Duration (hours): "))
screen_time = float(input("Enter Screen Time (minutes): "))
exercise = float(input("Enter Exercise (minutes): "))
stress = float(input("Enter Stress Level (0-10): "))

# Step 3: Arrange input (IMPORTANT ORDER)
user_input = [[sleep_duration, screen_time, exercise, stress]]

# Step 4: Predict
prediction = model.predict(user_input)

# Step 5: Output result
print("\n🛌 Predicted Sleep Quality:", prediction[0])