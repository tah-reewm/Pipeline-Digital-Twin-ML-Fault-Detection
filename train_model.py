
import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_PATH = "dataset/pipeline_fault_dataset_v3.csv"
MODEL_DIR = "models"

MODEL_PATH = os.path.join(MODEL_DIR, "pipeline_model_v3.joblib")
METRICS_PATH = os.path.join(MODEL_DIR, "model_metrics_v3.json")
CM_PATH = os.path.join(MODEL_DIR, "confusion_matrix_v3.png")
DISTRIBUTION_PATH = os.path.join(MODEL_DIR, "fault_distribution_v3.png")

RANDOM_STATE = 42

FEATURES = ["P_all", "Q_all"]

CLASS_NAMES = {
    0: "Normal",
    1: "Leakage",
    2: "Blockage",
    3: "Pressure Surge"
}

os.makedirs(MODEL_DIR, exist_ok=True)

# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\n========== LOADING DATASET ==========")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

required_columns = [
    "Time", "P_all", "Q_all", "Labels",
    "Fault_Type", "Data_Source", "Scenario_ID"
]

if not all(col in df.columns for col in required_columns):
    raise ValueError("Dataset is missing required columns.")

if df[required_columns].isnull().any().any():
    raise ValueError("Dataset contains missing values.")

if not np.isfinite(df[FEATURES].to_numpy(dtype=float)).all():
    raise ValueError("Pressure or flow contains invalid numerical values.")

expected_labels = {0, 1, 2, 3}

if set(df["Labels"].unique()) != expected_labels:
    raise ValueError("Dataset must contain all four labels.")

# Confirm each scenario has only one label
scenario_label_counts = df.groupby("Scenario_ID")["Labels"].nunique()

if not (scenario_label_counts == 1).all():
    raise ValueError("A scenario contains multiple fault labels.")

# ==========================================
# 3. SCENARIO-AWARE TRAIN / TEST SPLIT
# ==========================================

print("\n========== SCENARIO-AWARE SPLITTING ==========")

rng = np.random.default_rng(RANDOM_STATE)

train_indices = []
test_indices = []

# Normal data: chronological 80/20 split
normal_df = (
    df[df["Labels"] == 0]
    .sort_values("Time")
)

normal_split = int(len(normal_df) * 0.80)

normal_train = normal_df.iloc[:normal_split]
normal_test = normal_df.iloc[normal_split:]

train_indices.extend(normal_train.index.tolist())
test_indices.extend(normal_test.index.tolist())

# Synthetic fault data: hold out two complete scenarios
held_out_scenarios = {}

for label in [1, 2, 3]:

    class_df = df[df["Labels"] == label]

    scenarios = sorted(class_df["Scenario_ID"].unique())

    if len(scenarios) != 10:
        raise ValueError(
            f"Expected 10 scenarios for {CLASS_NAMES[label]}, "
            f"but found {len(scenarios)}."
        )

    shuffled_scenarios = rng.permutation(scenarios)

    test_scenarios = shuffled_scenarios[:2]
    train_scenarios = shuffled_scenarios[2:]

    held_out_scenarios[CLASS_NAMES[label]] = (
        test_scenarios.tolist()
    )

    class_train = class_df[
        class_df["Scenario_ID"].isin(train_scenarios)
    ]

    class_test = class_df[
        class_df["Scenario_ID"].isin(test_scenarios)
    ]

    train_indices.extend(class_train.index.tolist())
    test_indices.extend(class_test.index.tolist())

# Create final training and testing datasets
train_df = df.loc[train_indices].copy()
test_df = df.loc[test_indices].copy()

X_train = train_df[FEATURES]
y_train = train_df["Labels"]

X_test = test_df[FEATURES]
y_test = test_df["Labels"]

# Verify no synthetic scenario appears in both sets
train_scenarios = set(
    train_df.loc[
        train_df["Labels"] != 0, "Scenario_ID"
    ]
)

test_scenarios = set(
    test_df.loc[
        test_df["Labels"] != 0, "Scenario_ID"
    ]
)

if train_scenarios.intersection(test_scenarios):
    raise ValueError("Scenario leakage detected!")

if set(y_train.unique()) != expected_labels:
    raise ValueError("Training data does not contain all labels.")

if set(y_test.unique()) != expected_labels:
    raise ValueError("Testing data does not contain all labels.")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining label distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting label distribution:")
print(y_test.value_counts().sort_index())

print("\nHeld-out synthetic scenarios:")
print(json.dumps(held_out_scenarios, indent=4))

print("\nScenario leakage check: PASSED")

# ==========================================
# 4. CREATE RANDOM FOREST MODEL
# ==========================================

print("\n========== MODEL CONFIGURATION ==========")

model = RandomForestClassifier(
    n_estimators=400,
    random_state=RANDOM_STATE,
    class_weight="balanced_subsample",
    min_samples_split=2,
    min_samples_leaf=2,
    n_jobs=-1
)

print("Algorithm: Random Forest")
print("Input features:", FEATURES)
print("Output classes:", list(CLASS_NAMES.values()))

# ==========================================
# 5. TRAIN MODEL
# ==========================================

print("\n========== TRAINING MODEL ==========")

model.fit(X_train, y_train)

print("Model training completed successfully!")

# ==========================================
# 6. MAKE PREDICTIONS
# ==========================================

print("\n========== MAKING PREDICTIONS ==========")

y_pred = model.predict(X_test)

# ==========================================
# 7. EVALUATE MODEL
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

balanced_accuracy = balanced_accuracy_score(
    y_test, y_pred
)

macro_precision = precision_score(
    y_test, y_pred, average="macro", zero_division=0
)

macro_recall = recall_score(
    y_test, y_pred, average="macro", zero_division=0
)

macro_f1 = f1_score(
    y_test, y_pred, average="macro", zero_division=0
)

weighted_f1 = f1_score(
    y_test, y_pred, average="weighted", zero_division=0
)

print("\n========== MODEL PERFORMANCE ==========")

print(f"Accuracy:           {accuracy * 100:.2f}%")
print(f"Balanced Accuracy:  {balanced_accuracy * 100:.2f}%")
print(f"Macro Precision:    {macro_precision * 100:.2f}%")
print(f"Macro Recall:       {macro_recall * 100:.2f}%")
print(f"Macro F1 Score:     {macro_f1 * 100:.2f}%")
print(f"Weighted F1 Score:  {weighted_f1 * 100:.2f}%")

print("\n========== CLASSIFICATION REPORT ==========")

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1, 2, 3],
    target_names=list(CLASS_NAMES.values()),
    zero_division=0
)

print(report)

report_dict = classification_report(
    y_test,
    y_pred,
    labels=[0, 1, 2, 3],
    target_names=list(CLASS_NAMES.values()),
    output_dict=True,
    zero_division=0
)

# ==========================================
# 8. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1, 2, 3]
)

print("\n========== CONFUSION MATRIX ==========")
print(cm)

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=list(CLASS_NAMES.values()),
    yticklabels=list(CLASS_NAMES.values())
)

plt.title("Pipeline Fault Detection - Confusion Matrix")
plt.xlabel("Predicted Condition")
plt.ylabel("Actual Condition")
plt.tight_layout()

plt.savefig(CM_PATH, dpi=300)
plt.close()

print("Confusion matrix saved:", CM_PATH)

# ==========================================
# 9. FAULT DISTRIBUTION GRAPH
# ==========================================

plt.figure(figsize=(10, 7))

for label, name in CLASS_NAMES.items():

    subset = df[df["Labels"] == label]

    plt.scatter(
        subset["P_all"],
        subset["Q_all"],
        label=name,
        alpha=0.35,
        s=8
    )

plt.title("Pipeline Fault Condition Distribution")
plt.xlabel("Pressure")
plt.ylabel("Flow Rate")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(DISTRIBUTION_PATH, dpi=300)
plt.close()

print("Fault distribution saved:", DISTRIBUTION_PATH)

# ==========================================
# 10. SAVE TRAINED MODEL
# ==========================================

joblib.dump(model, MODEL_PATH)

print("\nTrained model saved:", MODEL_PATH)

# ==========================================
# 11. SAVE METRICS
# ==========================================

metrics = {
    "dataset": DATA_PATH,
    "algorithm": "Random Forest",
    "features": FEATURES,
    "class_names": CLASS_NAMES,
    "random_state": RANDOM_STATE,
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test)),
    "accuracy": float(accuracy),
    "balanced_accuracy": float(balanced_accuracy),
    "macro_precision": float(macro_precision),
    "macro_recall": float(macro_recall),
    "macro_f1": float(macro_f1),
    "weighted_f1": float(weighted_f1),
    "classification_report": report_dict,
    "confusion_matrix": cm.tolist(),
    "held_out_scenarios": held_out_scenarios,
    "split_method": (
        "Scenario-aware synthetic split; "
        "chronological normal split"
    ),
    "limitations": (
        "Evaluation uses simplified synthetic fault scenarios "
        "and one original Normal Simulink sequence. "
        "It does not establish real-world field performance."
    )
}

with open(METRICS_PATH, "w") as file:
    json.dump(metrics, file, indent=4)

print("Metrics saved:", METRICS_PATH)

# ==========================================
# 12. FINAL SUMMARY
# ==========================================

print("\n========================================")
print(" PIPELINE FAULT DETECTION TRAINING DONE")
print("========================================")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Macro F1: {macro_f1 * 100:.2f}%")

print("\nGenerated files:")
print(MODEL_PATH)
print(METRICS_PATH)
print(CM_PATH)
print(DISTRIBUTION_PATH)

print("\nAll training and evaluation steps completed!")
