import joblib
import pandas as pd

# Load the trained model
model = joblib.load("model.pkl")

# Enter soil and weather values
data = pd.DataFrame([{
    "N": 80,
    "P": 40,
    "K": 60,
    "temperature": 30,
    "humidity": 100,
    "ph": 9,
    "rainfall": 100
}])

# Predict crop
probs=model.predict_proba(data)[0]
top3=probs.argsort()[-3:][::-1]
for rank, i in enumerate(top3, 1):
    print(f"{rank}. {model.classes_[i]}  ({probs[i]* 100:.1f}%)")
prediction = model.predict(data)

print("Recommended Crop:", prediction[0])