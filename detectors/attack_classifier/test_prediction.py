from .predict_attack import predict_attack
# Sample input containing all 8 required features
sample_features = {
    "prediction_confidence": 0.92,
    "activation_mean": 0.14,
    "activation_std": 0.20,
    "activation_sparsity": 0.10,
    "activation_skewness": 1.90,
    "confidence_variation": 0.06,
    "prediction_flip_rate": 0.09,
    "input_gradient_norm": 22.30
}

result = predict_attack(sample_features)



print("\nClass probabilities:")
for attack, probability in result["probabilities"].items():
    print(f"{attack}: {probability}")