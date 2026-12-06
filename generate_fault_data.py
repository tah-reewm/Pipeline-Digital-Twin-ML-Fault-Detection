
import numpy as np
import pandas as pd
from pathlib import Path

# ==================================================
# CONFIGURATION
# ==================================================

SEED = 42
rng = np.random.default_rng(SEED)

SCENARIOS_PER_FAULT = 10

DATASET_DIR = Path("dataset")
DATASET_DIR.mkdir(exist_ok=True)

PRESSURE_FILE = DATASET_DIR / "pressure_data.csv"
FLOW_FILE = DATASET_DIR / "flow_data.csv"

OUTPUT_FILE = DATASET_DIR / "pipeline_fault_dataset_v3.csv"
SYNTHETIC_FILE = DATASET_DIR / "synthetic_fault_scenarios_v3.csv"

# ==================================================
# LOAD ORIGINAL SIMULINK DATA
# ==================================================

pressure_df = pd.read_csv(PRESSURE_FILE)
flow_df = pd.read_csv(FLOW_FILE)

def extract_time(series):
    return (
        series.astype(str)
        .str.extract(
            r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
        )[0]
        .astype(float)
        .to_numpy()
    )

time = extract_time(pressure_df["Time"])
flow_time = extract_time(flow_df["Time"])

P = pd.to_numeric(
    pressure_df["Data"], errors="coerce"
).to_numpy(dtype=float)

Q = pd.to_numeric(
    flow_df["Data"], errors="coerce"
).to_numpy(dtype=float)

if len(P) != len(Q) or len(P) != len(time):
    raise ValueError("Pressure, flow and time lengths do not match.")

if not np.allclose(time, flow_time):
    raise ValueError("Pressure and flow timestamps do not match.")

if not np.isfinite(P).all() or not np.isfinite(Q).all():
    raise ValueError("Original data contains invalid values.")

n = len(P)

p_mean = np.mean(P)
q_mean = np.mean(Q)

p_std = np.std(P)
q_std = np.std(Q)

if p_std == 0 or q_std == 0:
    raise ValueError("Signal standard deviation cannot be zero.")

t = np.linspace(0, 1, n)

# ==================================================
# NOISE AND VARIATION
# ==================================================

def add_noise(signal, signal_std):
    white_noise = rng.normal(0, 1, n)

    raw_smooth = rng.normal(0, 1, n)
    kernel_size = int(rng.integers(15, 51))
    kernel = np.ones(kernel_size) / kernel_size

    smooth_noise = np.convolve(
        raw_smooth, kernel, mode="same"
    )

    combined_noise = white_noise + 0.6 * smooth_noise

    combined_noise /= (
        np.std(combined_noise) + 1e-12
    )

    noise_level = rng.uniform(0.015, 0.045)

    return signal + combined_noise * signal_std * noise_level


def gradual_event(start, duration):
    end = min(start + duration, 0.98)

    ramp = np.clip(
        (t - start) / max(end - start, 1e-9),
        0,
        1
    )

    # Smooth transition into the fault
    return ramp * ramp * (3 - 2 * ramp)


# ==================================================
# LEAKAGE - LABEL 1
# ==================================================

def generate_leakage():
    severity = rng.uniform(0.12, 0.30)
    flow_response = rng.uniform(0.10, 0.25)

    start = rng.uniform(0.10, 0.55)
    duration = rng.uniform(0.25, 0.65)

    event = gradual_event(start, duration)

    # Simplified assumption:
    # pressure decreases and flow magnitude increases
    pressure = (
        P
        - p_std * severity * event
        + p_std * 0.04 * np.sin(
            2 * np.pi * rng.uniform(1, 4) * t
        ) * event
    )

    flow = (
        Q
        + np.sign(q_mean) * q_std
        * flow_response * event
    )

    pressure = add_noise(pressure, p_std)
    flow = add_noise(flow, q_std)

    return pressure, flow


# ==================================================
# BLOCKAGE - LABEL 2
# ==================================================

def generate_blockage():
    severity = rng.uniform(0.15, 0.35)
    flow_reduction = rng.uniform(0.20, 0.50)

    start = rng.uniform(0.10, 0.50)
    duration = rng.uniform(0.30, 0.70)

    event = gradual_event(start, duration)

    # Simplified assumption:
    # upstream pressure rises and flow magnitude reduces
    pressure = (
        P
        + p_std * severity * event
    )

    flow = (
        Q
        - np.sign(q_mean) * q_std
        * flow_reduction * event
    )

    pressure = add_noise(pressure, p_std)
    flow = add_noise(flow, q_std)

    return pressure, flow


# ==================================================
# PRESSURE SURGE - LABEL 3
# ==================================================

def generate_pressure_surge():
    amplitude = rng.uniform(1.0, 2.2)
    center = rng.uniform(0.20, 0.80)
    width = rng.uniform(0.012, 0.045)

    pulse = np.exp(
        -0.5 * ((t - center) / width) ** 2
    )

    # Damped oscillation after the pressure pulse
    after = np.maximum(t - center, 0)

    frequency = rng.uniform(5, 15)
    decay = rng.uniform(0.035, 0.12)

    oscillation = (
        np.sin(2 * np.pi * frequency * after)
        * np.exp(-after / decay)
    )

    pressure = (
        P
        + p_std * amplitude * pulse
        + p_std * rng.uniform(0.08, 0.20) * oscillation
    )

    flow = (
        Q
        - np.sign(q_mean) * q_std
        * rng.uniform(0.10, 0.25) * pulse
        + q_std * rng.uniform(0.03, 0.08) * oscillation
    )

    pressure = add_noise(pressure, p_std)
    flow = add_noise(flow, q_std)

    return pressure, flow


# ==================================================
# ORIGINAL NORMAL DATA
# ==================================================

normal_data = pd.DataFrame({
    "Time": time,
    "P_all": P,
    "Q_all": Q,
    "Labels": 0,
    "Fault_Type": "Normal",
    "Data_Source": "Original_Simulink",
    "Scenario_ID": "NORMAL_ORIGINAL"
})

# ==================================================
# GENERATE MULTIPLE FAULT SCENARIOS
# ==================================================

generators = {
    1: ("Leakage", generate_leakage),
    2: ("Blockage", generate_blockage),
    3: ("Pressure Surge", generate_pressure_surge)
}

synthetic_frames = []

for label, (fault_name, generator) in generators.items():

    for scenario_number in range(1, SCENARIOS_PER_FAULT + 1):

        print(
            f"Generating {fault_name}: "
            f"scenario {scenario_number}/{SCENARIOS_PER_FAULT}"
        )

        fault_pressure, fault_flow = generator()

        scenario_id = (
            f"{fault_name.upper().replace(' ', '_')}_"
            f"{scenario_number:02d}"
        )

        fault_df = pd.DataFrame({
            "Time": time,
            "P_all": fault_pressure,
            "Q_all": fault_flow,
            "Labels": label,
            "Fault_Type": fault_name,
            "Data_Source": "Synthetic_Python",
            "Scenario_ID": scenario_id
        })

        synthetic_frames.append(fault_df)

# ==================================================
# COMBINE AND SAVE
# ==================================================

synthetic_data = pd.concat(
    synthetic_frames,
    ignore_index=True
)

combined_data = pd.concat(
    [normal_data, synthetic_data],
    ignore_index=True
)

combined_data = combined_data.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

synthetic_data.to_csv(
    SYNTHETIC_FILE,
    index=False
)

combined_data.to_csv(
    OUTPUT_FILE,
    index=False
)

# ==================================================
# GENERATION SUMMARY
# ==================================================

print("\n========== GENERATION SUMMARY ==========")

print("Original Normal records:", len(normal_data))
print("Synthetic fault records:", len(synthetic_data))
print("Total records:", len(combined_data))

print("\nCLASS DISTRIBUTION")
print(combined_data["Fault_Type"].value_counts())

print("\nSCENARIO COUNTS")
print(
    synthetic_data.groupby("Fault_Type")["Scenario_ID"]
    .nunique()
)

print("\nDATA SOURCE COUNTS")
print(combined_data["Data_Source"].value_counts())

print("\nSAVED FILES")
print(OUTPUT_FILE)
print(SYNTHETIC_FILE)

print("\nOriginal Simulink datasets were not modified.")
