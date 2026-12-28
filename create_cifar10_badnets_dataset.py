import os
import pickle
import numpy as np
from PIL import Image
import csv

# ============================================================
# CONFIGURATION
# ============================================================

CIFAR10_TEST_BATCH = "cifar10/cifar-10-batches-py/test_batch"

OUTPUT_ROOT = "cifar10_badnets"

CLEAN_DIR = os.path.join(OUTPUT_ROOT, "clean")
BACKDOORED_DIR = os.path.join(OUTPUT_ROOT, "backdoored")

TARGET_LABEL = 0  # Airplane

CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

# ============================================================
# LOAD CIFAR-10 TEST DATA
# ============================================================

with open(CIFAR10_TEST_BATCH, "rb") as f:
    batch = pickle.load(f, encoding="bytes")

images = batch[b"data"]
labels = batch[b"labels"]

images = images.reshape(-1, 3, 32, 32)
images = images.transpose(0, 2, 3, 1)

print("Loaded CIFAR-10 test dataset")
print("Total images:", len(images))

# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

for class_name in CLASS_NAMES:
    os.makedirs(os.path.join(CLEAN_DIR, class_name), exist_ok=True)

os.makedirs(BACKDOORED_DIR, exist_ok=True)

# ============================================================
# CREATE BADNETS TRIGGER
# White 3x3 patch bottom-right
# ============================================================

def apply_badnets_trigger(image):
    triggered = image.copy()

    triggered[-3:, -3:, :] = 255

    return triggered

# ============================================================
# SAVE DATASET
# ============================================================

manifest_path = os.path.join(
    OUTPUT_ROOT,
    "metadata.csv"
)

manifest_rows = []

for index, (image, original_label) in enumerate(zip(images, labels)):

    original_class = CLASS_NAMES[original_label]

    clean_image = Image.fromarray(image.astype(np.uint8))

    triggered_image = apply_badnets_trigger(image)

    backdoor_image = Image.fromarray(
        triggered_image.astype(np.uint8)
    )

    clean_filename = f"clean_{index:05d}.png"
    backdoor_filename = f"backdoor_{index:05d}.png"

    clean_path = os.path.join(
        CLEAN_DIR,
        original_class,
        clean_filename
    )

    backdoor_path = os.path.join(
        BACKDOORED_DIR,
        backdoor_filename
    )

    clean_image.save(clean_path)
    backdoor_image.save(backdoor_path)

    manifest_rows.append({
        "sample_id": index,
        "original_label": original_label,
        "original_class": original_class,
        "target_label": TARGET_LABEL,
        "target_class": CLASS_NAMES[TARGET_LABEL],
        "clean_image": clean_filename,
        "backdoored_image": backdoor_filename,
    })

# ============================================================
# SAVE METADATA
# ============================================================

with open(manifest_path, "w", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "sample_id",
            "original_label",
            "original_class",
            "target_label",
            "target_class",
            "clean_image",
            "backdoored_image",
        ]
    )

    writer.writeheader()
    writer.writerows(manifest_rows)

# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("CIFAR-10 BADNETS DATASET CREATED")
print("=" * 60)

print("Total clean images      :", len(images))
print("Total backdoored images :", len(images))
print("Trigger                 : White 3x3 bottom-right")
print("Target label            :", TARGET_LABEL)
print("Target class            :", CLASS_NAMES[TARGET_LABEL])
print("Output directory        :", OUTPUT_ROOT)
print("Metadata                :", manifest_path)

print("=" * 60)
