
import pandas as pd
import joblib
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "pipeline_fault_dataset_v3.csv"
MODEL_PATH = BASE_DIR / "models" / "pipeline_model_v3.joblib"

CLASS_NAMES = {
    0: "Normal",
    1: "Leakage",
    2: "Blockage",
    3: "Pressure Surge"
}

# Load dataset and model
df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

# Reproduce the same scenario-aware test split
test_parts = []

normal = df[df["Labels"] == 0].sort_values("Time")
normal_split = int(len(normal) * 0.80)
test_parts.append(normal.iloc[normal_split:])

held_out = {
    1: ["LEAKAGE_06", "LEAKAGE_07"],
    2: ["BLOCKAGE_05", "BLOCKAGE_09"],
    3: ["PRESSURE_SURGE_01", "PRESSURE_SURGE_10"]
}

for label, scenarios in held_out.items():
    part = df[
        (df["Labels"] == label)
        & (df["Scenario_ID"].isin(scenarios))
    ]
    test_parts.append(part)

test_df = pd.concat(test_parts)

X_test = test_df[["P_all", "Q_all"]]
y_test = test_df["Labels"]

# Predict
predictions = model.predict(X_test)

# Results
print("\n========== HELD-OUT TEST RESULTS ==========")

print("Test records:", len(test_df))
print(
    f"Accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%"
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        labels=[0, 1, 2, 3],
        target_names=list(CLASS_NAMES.values()),
        zero_division=0
    )
)

# Show a few individual predictions
results = test_df[["P_all", "Q_all", "Labels"]].copy()
results["Predicted_Label"] = predictions
results["Actual_Condition"] = results["Labels"].map(CLASS_NAMES)
results["Predicted_Condition"] = results["Predicted_Label"].map(CLASS_NAMES)
results["Correct"] = (
    results["Labels"] == results["Predicted_Label"]
)

print("\n========== SAMPLE PREDICTIONS ==========")
print(results.sample(20, random_state=42).to_string(index=False))

# Save detailed predictions
output_path = BASE_DIR / "models" / "prediction_test_results.csv"
results.to_csv(output_path, index=False)

print("\nDetailed results saved:", output_path)
print("\nPREDICTION TEST COMPLETED!")
