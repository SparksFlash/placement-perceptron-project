from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "placement.csv"


def load_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    data = np.genfromtxt(DATA_PATH, delimiter=",", skip_header=1)
    features = data[:, :2].astype(np.float32)
    labels = data[:, 2].astype(np.int64)
    return features, labels


def train_perceptron(features: np.ndarray, labels: np.ndarray):
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std = np.where(std == 0, 1.0, std)

    scaled = (features - mean) / std
    weights = np.zeros(scaled.shape[1], dtype=np.float32)
    bias = 0.0
    learning_rate = 0.1

    for _ in range(1000):
        errors = 0
        for x_row, y_val in zip(scaled, labels):
            target = 1 if y_val == 1 else -1
            activation = float(np.dot(weights, x_row) + bias)
            prediction = 1 if activation >= 0 else -1
            if prediction != target:
                weights += learning_rate * target * x_row
                bias += learning_rate * target
                errors += 1
        if errors == 0:
            break

    return {
        "mean": mean,
        "std": std,
        "weights": weights,
        "bias": bias,
    }


def predict_label(cgpa: float, resume_score: float) -> int:
    x = np.array([cgpa, resume_score], dtype=np.float32)
    scaled = (x - MODEL["mean"]) / MODEL["std"]
    score = float(np.dot(MODEL["weights"], scaled) + MODEL["bias"])
    return 1 if score >= 0 else 0


FEATURES, LABELS = load_dataset()
MODEL = train_perceptron(FEATURES, LABELS)

app = FastAPI(title="Placement Perceptron API")


class PredictionRequest(BaseModel):
    cgpa: float = Field(..., description="Student CGPA")
    resume_score: float = Field(..., description="Resume score")


class PredictionResponse(BaseModel):
    prediction: int
    label: str
    cgpa: float
    resume_score: float


@app.get("/")
def root():
    return {
        "message": "Placement prediction API is running",
        "dataset_path": DATA_PATH.name,
        "input_fields": ["cgpa", "resume_score"],
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest):
    try:
        prediction = predict_label(payload.cgpa, payload.resume_score)
        label = "Placed" if prediction == 1 else "Not Placed"

        return PredictionResponse(
            prediction=prediction,
            label=label,
            cgpa=payload.cgpa,
            resume_score=payload.resume_score,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
