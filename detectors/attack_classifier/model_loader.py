
import os
import torch

from .dnn_model import AttackClassifierV3

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")

MODEL_PATH = os.path.join(
    ARTIFACT_DIR,
    "attack_classifier_v3.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_attack_classifier():

    model = AttackClassifierV3(
        input_size=8,
        num_classes=4
    )

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model, DEVICE
