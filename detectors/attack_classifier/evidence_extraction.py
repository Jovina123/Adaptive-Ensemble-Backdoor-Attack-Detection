
import numpy as np
import torch
from scipy.stats import skew


FEATURE_NAMES = [
    "prediction_confidence",
    "activation_mean",
    "activation_std",
    "activation_sparsity",
    "activation_skewness",
    "confidence_variation",
    "prediction_flip_rate",
    "input_gradient_norm"
]


def extract_model_features(model, images, device=None):

    if images.ndim == 3:
        images = images.unsqueeze(0)

    if device is None:
        device = next(model.parameters()).device

    images = images.to(device)
    model.eval()

    captured = {}

    def activation_hook(module, inputs):
        captured["activation"] = inputs[0]

    hook = model.linear.register_forward_pre_hook(
        activation_hook
    )

    try:
        # Original predictions and activations
        with torch.no_grad():
            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)

            confidence, predicted_class = probabilities.max(dim=1)

            activation = captured["activation"].detach()

            activation_np = activation.cpu().numpy()

            activation_mean = activation_np.mean(axis=1)
            activation_std = activation_np.std(axis=1)

            activation_sparsity = (
                np.abs(activation_np) < 1e-6
            ).mean(axis=1)

            activation_skewness = skew(
                activation_np, axis=1
            )

        # Horizontal flip comparison
        with torch.no_grad():
            flipped_images = torch.flip(images, dims=[3])

            flipped_logits = model(flipped_images)

            flipped_probabilities = torch.softmax(
                flipped_logits, dim=1
            )

            flipped_confidence, flipped_class = (
                flipped_probabilities.max(dim=1)
            )

        confidence_variation = torch.abs(
            confidence - flipped_confidence
        )

        prediction_flip_rate = (
            predicted_class != flipped_class
        ).float()

        # Input gradient norm
        gradient_images = (
            images.detach().clone().requires_grad_(True)
        )

        model.zero_grad(set_to_none=True)

        gradient_logits = model(gradient_images)

        selected_logits = gradient_logits.gather(
            1, predicted_class.unsqueeze(1)
        ).sum()

        gradients = torch.autograd.grad(
            selected_logits,
            gradient_images
        )[0]

        input_gradient_norm = gradients.flatten(
            start_dim=1
        ).norm(p=2, dim=1)

        # Combine all eight features
        feature_matrix = np.column_stack([
            confidence.cpu().numpy(),
            activation_mean,
            activation_std,
            activation_sparsity,
            activation_skewness,
            confidence_variation.cpu().numpy(),
            prediction_flip_rate.cpu().numpy(),
            input_gradient_norm.detach().cpu().numpy()
        ])

        return feature_matrix.astype(np.float32)

    finally:
        hook.remove()
