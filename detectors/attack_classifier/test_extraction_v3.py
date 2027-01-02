import torch
from torchvision import models

from detectors.attack_classifier.evidence_extraction import (
    extract_model_features
)

# Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Create a ResNet18 model for testing
model = models.resnet18(num_classes=10)

# Rename the final layer to match your CIFAR-10 architecture
model.linear = model.fc

model = model.to(device)
model.eval()

# Generate a sample CIFAR-10-shaped image
sample_image = torch.rand(1, 3, 32, 32)

# Extract features
features = extract_model_features(
    model,
    sample_image,
    device
)

print("Feature extraction successful!")
print("Feature shape:", features.shape)

print("\nExtracted features:")

for name, value in zip(
    [
        "prediction_confidence",
        "activation_mean",
        "activation_std",
        "activation_sparsity",
        "activation_skewness",
        "confidence_variation",
        "prediction_flip_rate",
        "input_gradient_norm"
    ],
    features[0]
):
    print(f"{name}: {value:.6f}")