
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

# ==========================================
# 1. LOAD TRAINED MODEL
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "pipeline_model_compressed.joblib"

CLASS_NAMES = {
    0: "Normal",
    1: "Leakage",
    2: "Blockage",
    3: "Pressure Surge"
}

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}\n"
        "Please run train_model.py first."
    )

model = joblib.load(MODEL_PATH)

print("Pipeline fault detection model loaded successfully!")

# ==========================================
# 2. PREDICTION FUNCTION
# ==========================================

def predict_fault(pressure, flow_rate):

    try:
        pressure = float(pressure)
        flow_rate = float(flow_rate)
    except (ValueError, TypeError):
        raise ValueError(
            "Pressure and flow rate must be valid numbers."
        )

    if not np.isfinite(pressure) or not np.isfinite(flow_rate):
        raise ValueError(
            "Pressure and flow rate must be finite numbers."
        )

    input_data = pd.DataFrame(
        [[pressure, flow_rate]],
        columns=["P_all", "Q_all"]
    )

    prediction = int(model.predict(input_data)[0])

    condition = CLASS_NAMES[prediction]

    return prediction, condition


# ==========================================
# 3. INTERACTIVE PREDICTION
# ==========================================

def main():

    print("\n====================================")
    print("   PIPELINE FAULT DETECTION SYSTEM")
    print("====================================")

    print("\nEnter pipeline measurements.")

    try:
        pressure = input("Enter pressure: ")
        flow_rate = input("Enter flow rate: ")

        label, condition = predict_fault(
            pressure,
            flow_rate
        )

        print("\n========== PREDICTION RESULT ==========")

        print(f"Pressure: {float(pressure)}")
        print(f"Flow rate: {float(flow_rate)}")
        print(f"Predicted label: {label}")
        print(f"Detected condition: {condition}")

        print("======================================")

    except ValueError as error:
        print("\nInput error:", error)


if __name__ == "__main__":
    main()

