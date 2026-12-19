"""Dataset generation and hospital-wise data splitting.

A synthetic diabetes-like dataset is generated so the project runs anywhere
without downloading data. In a real deployment each hospital would load its
own private CSV/database here instead. Patient data never leaves the
HospitalClient objects created from these partitions.
"""
import numpy as np

FEATURES = ["age", "glucose", "blood_pressure", "bmi", "insulin", "pedigree"]

# Fixed public scaling constants (feature centre and scale).
# Using fixed constants keeps model weights comparable across hospitals
# without sharing any hospital's private data statistics.
CENTRE = np.array([45.0, 120.0, 75.0, 30.0, 90.0, 0.5])
SCALE = np.array([15.0, 30.0, 12.0, 6.0, 60.0, 0.35])

# True (hidden) relationship used only to generate labels.
TRUE_W = np.array([0.55, 1.25, 0.35, 0.85, 0.30, 0.45])
TRUE_B = -0.55


def _generate(rng, n, age_mean, glucose_mean, bmi_mean):
    age = np.clip(rng.normal(age_mean, 13, n), 18, 90)
    glucose = np.clip(rng.normal(glucose_mean, 28, n), 60, 220)
    bp = np.clip(rng.normal(74 + 0.12 * (age - 45), 11, n), 45, 120)
    bmi = np.clip(rng.normal(bmi_mean, 5.5, n), 16, 55)
    insulin = np.clip(rng.normal(85 + 1.1 * (glucose - 120), 55, n), 10, 350)
    pedigree = np.clip(rng.normal(0.5, 0.33, n), 0.05, 2.0)
    X = np.column_stack([age, glucose, bp, bmi, insulin, pedigree])
    z = ((X - CENTRE) / SCALE) @ TRUE_W + TRUE_B + rng.normal(0, 0.55, n)
    y = (1 / (1 + np.exp(-z)) > rng.random(n)).astype(int)
    return X, y


def make_hospital_data(seed=42):
    """Return (hospital_partitions, X_test, y_test).

    Hospitals have different patient distributions (non-IID data):
    a large city hospital, a mixed urban hospital, a rural hospital and
    a small hospital with younger patients.
    """
    rng = np.random.default_rng(seed)
    specs = [
        ("Hospital A (City)", 420, 52, 128, 31.5),
        ("Hospital B (Urban)", 340, 46, 121, 30.0),
        ("Hospital C (Rural)", 230, 49, 117, 28.2),
        ("Hospital D (Small)", 150, 38, 113, 27.4),
    ]
    hospitals = []
    for name, n, age_m, glu_m, bmi_m in specs:
        X, y = _generate(rng, n, age_m, glu_m, bmi_m)
        hospitals.append({"name": name, "X": X, "y": y})
    X_test, y_test = _generate(rng, 500, 47, 121, 29.8)
    return hospitals, X_test, y_test


def scale_features(X):
    return (X - CENTRE) / SCALE
