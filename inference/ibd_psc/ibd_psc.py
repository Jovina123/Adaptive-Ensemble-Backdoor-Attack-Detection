
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


class IBDPSCDetector:
    def __init__(
        self,
        model,
        n=5,
        xi=0.6,
        threshold=0.9,
        scale=1.5,
        device=None
    ):
        if n < 1:
            raise ValueError("n must be at least 1")

        if scale <= 0:
            raise ValueError("scale must be positive")

        self.device = torch.device(
            device if device is not None else
            ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.model = model.to(self.device)
        self.model.eval()

        self.n = n
        self.xi = xi
        self.threshold = threshold
        self.scale = scale

        self.start_index = None

    def count_bn_layers(self):
        return sum(
            1 for module in self.model.modules()
            if isinstance(module, nn.BatchNorm2d)
        )

    def get_bn_indices(self):
        total_bn = self.count_bn_layers()
        return list(reversed(range(total_bn)))

    def scale_model(self, model, bn_indices):
        scaled_model = copy.deepcopy(model)
        bn_count = 0

        with torch.no_grad():
            for module in scaled_model.modules():
                if isinstance(module, nn.BatchNorm2d):
                    if bn_count in bn_indices:
                        if module.weight is not None:
                            module.weight.mul_(self.scale)

                        if module.bias is not None:
                            module.bias.mul_(self.scale)

                    bn_count += 1

        scaled_model.eval()
        return scaled_model

    def find_start_index(self, val_loader):
        bn_indices = self.get_bn_indices()

        if not bn_indices:
            self.start_index = None
            return None

        for i in range(len(bn_indices)):
            selected_indices = bn_indices[:i + 1]

            scaled_model = self.scale_model(
                self.model,
                selected_indices
            )

            correct = 0
            total = 0

            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(self.device)
                    labels = labels.to(self.device)

                    outputs = scaled_model(images)
                    predictions = outputs.argmax(dim=1)

                    correct += (
                        predictions == labels
                    ).sum().item()

                    total += labels.size(0)

            if total == 0:
                raise ValueError(
                    "Validation loader is empty"
                )

            error_rate = 1 - correct / total

            if error_rate > self.xi:
                self.start_index = i
                return i

        self.start_index = len(bn_indices) - 1
        return self.start_index

    def calculate_psc(self, inputs):
        inputs = inputs.to(self.device)

        with torch.no_grad():
            original_output = self.model(inputs)
            original_prediction = original_output.argmax(
                dim=1
            )

        bn_indices = self.get_bn_indices()

        if not bn_indices:
            raise ValueError(
                "The model has no BatchNorm2d layers"
            )

        if self.start_index is not None:
            bn_indices = bn_indices[
                :self.start_index + 1
            ]

        confidence_scores = []

        for _ in range(self.n):
            scaled_model = self.scale_model(
                self.model,
                bn_indices
            )

            with torch.no_grad():
                output = scaled_model(inputs)
                probabilities = F.softmax(
                    output, dim=1
                )

                confidence = probabilities.gather(
                    1,
                    original_prediction.unsqueeze(1)
                ).squeeze(1)

                confidence_scores.append(confidence)

        return torch.stack(
            confidence_scores,
            dim=0
        ).mean(dim=0)

    def detect(self, inputs):
        psc_scores = self.calculate_psc(inputs)

        is_backdoor = (
            psc_scores >= self.threshold
        )

        return psc_scores, is_backdoor


if __name__ == "__main__":
    print("IBD-PSC detector module loaded successfully.")
