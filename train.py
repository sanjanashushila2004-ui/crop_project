import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score

df = pd.read_csv("Crop_recommendation.csv")
print("Rows:", len(df), "| Crops:", df["label"].nunique())

X = df.drop("label", axis=1)
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, pred) * 100, 2), "%")
print(classification_report(y_test, pred))

pred = model.predict(X_test)
print("Test accuracy:", round(accuracy_score(y_test, pred) * 100, 2), "%")
print(classification_report(y_test, pred))

# Confusion matrix (saved as a CSV you can open in Excel)
cm = pd.DataFrame(confusion_matrix(y_test, pred, labels=model.classes_),
                  index=model.classes_, columns=model.classes_)
cm.to_csv("confusion_matrix.csv")

# 5-fold cross-validation on all the data
scores = cross_val_score(RandomForestClassifier(n_estimators=200, random_state=42), X, y, cv=5)
print("Cross-validation:", (scores * 100).round(2), "| mean:", round(scores.mean() * 100, 2), "%")

# Which inputs matter most
imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("Feature importance:")
print((imp * 100).round(1))

joblib.dump(model, "model.pkl")
print("Saved model.pkl")


