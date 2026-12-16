import json
import joblib
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

def load_data():
    data_path = Path(__file__).parent / "data" / "ai4i2020.csv"
    df = pd.read_csv(data_path, encoding="utf-8-sig")
    df = df.rename(columns={
        "Air temperature [K]": "air_temp_k",
        "Process temperature [K]": "process_temp_k",
        "Rotational speed [rpm]": "rotational_speed_rpm",
        "Torque [Nm]": "torque_nm",
        "Tool wear [min]": "tool_wear_min"
    })
    features = [
        "air_temp_k",
        "process_temp_k",
        "rotational_speed_rpm",
        "torque_nm",
        "tool_wear_min"
    ]

    X = df[features]
    y = df["Machine failure"]
    return train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

def train_model(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=42
    )

    model.fit(X_train, y_train)
    return model
if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data()
    model = train_model(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    joblib.dump(model, "model.joblib")
    metrics = {
        "accuracy": accuracy,
        "f1_score": f1
    }
    with open("metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)
    print("Accuracy:", accuracy)
    print("F1 score:", f1)
    print("Model and metrics saved successfully!")
