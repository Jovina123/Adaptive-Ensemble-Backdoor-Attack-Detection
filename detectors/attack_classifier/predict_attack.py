
import os
import json
import torch
import torch.nn.functional as F

from .model_loader import load_attack_classifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")

SCALER_PATH = os.path.join(
    ARTIFACT_DIR,
    "scaler_params_v3.json"
)

FEATURE_PATH = os.path.join(
    ARTIFACT_DIR,
    "feature_names_v3.json"
)

# Load feature names
with open(FEATURE_PATH, "r") as file:
    FEATURE_NAMES = json.load(file)

# Load scaler parameters
with open(SCALER_PATH, "r") as file:
    scaler_params = json.load(file)

SCALER_MEAN = torch.tensor(
    scaler_params["mean"],
    dtype=torch.float32
)

SCALER_SCALE = torch.tensor(
    scaler_params["scale"],
    dtype=torch.float32
)

# Load trained DNN
model, DEVICE = load_attack_classifier()

CLASS_NAMES = ["BadNets", "Blend", "ISSBA", "IAD"]


def predict_attack(feature_values):

    # Arrange features in the same order used during training
    features = [
        feature_values[name]
        for name in FEATURE_NAMES
    ]

    input_tensor = torch.tensor(
        features,
        dtype=torch.float32
    )

    # Standardize features
    scaled_features = (
        input_tensor - SCALER_MEAN
    ) / SCALER_SCALE

    scaled_features = scaled_features.unsqueeze(0).to(DEVICE)

    # DNN prediction
    with torch.no_grad():
        output = model(scaled_features)

        probabilities = F.softmax(output, dim=1)[0]

        predicted_index = torch.argmax(probabilities).item()

    return {
        "predicted_attack": CLASS_NAMES[predicted_index],
        "confidence": round(
            probabilities[predicted_index].item(), 4
        ),
        "probabilities": {
            CLASS_NAMES[i]: round(
                probabilities[i].item(), 4
            )
            for i in range(len(CLASS_NAMES))
        }
    }
