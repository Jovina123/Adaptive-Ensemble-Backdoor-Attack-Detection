
from .evidence_extraction import (
    extract_model_features,
    FEATURE_NAMES
)

from .predict_attack import predict_attack


def characterize_attack(model, images, device=None):

    # Extract model features
    features = extract_model_features(
        model,
        images,
        device
    )

    # Convert features into dictionary
    feature_dict = {
        name: float(value)
        for name, value in zip(
            FEATURE_NAMES,
            features[0]
        )
    }

    # Get DNN prediction
    result = predict_attack(feature_dict)

    # Return only attack percentages
    percentages = {
        attack: round(probability * 100, 2)
        for attack, probability in result["probabilities"].items()
    }

    return percentages
