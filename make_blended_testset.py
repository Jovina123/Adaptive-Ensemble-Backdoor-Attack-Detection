import argparse
import csv
import os

import numpy as np
import torch
from PIL import Image


CIFAR10_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def make_pattern(seed):

    generator = torch.Generator().manual_seed(seed)

    return torch.randint(
        0, 256, (3, 32, 32),
        dtype=torch.uint8,
        generator=generator
    )


def blend(img_uint8, pattern, alpha):
    """img_uint8, pattern: uint8 tensors of shape (3, 32, 32)."""

    weight = torch.full((3, 32, 32), alpha, dtype=torch.float32)

    res = weight * pattern
    keep = 1.0 - weight

    return (keep * img_uint8.float() + res).type(torch.uint8)


def main():

    parser = argparse.ArgumentParser(
        description="Build a Blended poisoned test set."
    )
    parser.add_argument("--source", default="cifar10_badnets",
                        help="Folder with metadata.csv and clean/<class>/<image>.png")
    parser.add_argument("--output", default="cifar10_blended")
    parser.add_argument("--seed", type=int, default=666,
                        help="global_seed from train_Blended_CIFAR10.py")
    parser.add_argument("--alpha", type=float, default=0.2,
                        help="Blend weight (0.2 in your training script).")
    parser.add_argument("--target_label", type=int, default=1)
    parser.add_argument("--max_rows", type=int, default=0,
                        help="0 = all rows of metadata.csv")
    args = parser.parse_args()

    meta_in = os.path.join(args.source, "metadata.csv")

    with open(meta_in, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    if args.max_rows > 0:
        rows = rows[:args.max_rows]

    out_bd = os.path.join(args.output, "backdoored")
    os.makedirs(out_bd, exist_ok=True)

    # Re-use the clean images through a symlink instead of copying them.
    link_path = os.path.join(args.output, "clean")

    if not os.path.exists(link_path):

        os.symlink(
            os.path.abspath(os.path.join(args.source, "clean")),
            link_path
        )

    pattern = make_pattern(args.seed)

    Image.fromarray(
        pattern.permute(1, 2, 0).numpy()
    ).save(os.path.join(args.output, "pattern.png"))

    print("Seed          :", args.seed)
    print("Blend weight  :", args.alpha)
    print("Target class  :", args.target_label,
          "({})".format(CIFAR10_NAMES[args.target_label]))
    print("Rows          :", len(rows))
    print("Pattern mean  : {:.1f} (random noise should be near 127.5)".format(
        pattern.float().mean().item()))

    new_rows = []
    diffs = []

    for i, r in enumerate(rows):

        clean_path = os.path.join(
            args.source, "clean", r["original_class"], r["clean_image"]
        )

        img = Image.open(clean_path).convert("RGB")

        if img.size != (32, 32):

            raise ValueError(
                "Expected 32x32 images, got {} for {}".format(img.size, clean_path)
            )

        arr = torch.from_numpy(np.array(img)).permute(2, 0, 1).contiguous()

        out = blend(arr, pattern, args.alpha)

        diffs.append(
            (out.float() - arr.float()).abs().mean().item()
        )

        out_name = r["backdoored_image"]

        Image.fromarray(
            out.permute(1, 2, 0).numpy()
        ).save(os.path.join(out_bd, out_name))

        row = dict(r)
        row["target_label"] = str(args.target_label)
        row["target_class"] = CIFAR10_NAMES[args.target_label]
        row["backdoored_image"] = out_name
        new_rows.append(row)

        if (i + 1) % 2000 == 0:
            print("  written {} / {}".format(i + 1, len(rows)))

    with open(os.path.join(args.output, "metadata.csv"), "w", newline="") as f:

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(new_rows)

    print()
    print("Done.")
    print("Mean absolute pixel change per image: {:.1f} (out of 255)".format(
        float(np.mean(diffs))))
    print("Saved to:", args.output)
    print()
    print("Next: check that the Blended model really responds to it:")
    print(
        '  python3 check_asr.py --checkpoint "../BackdoorBox/experiments/'
        'ResNet-18_CIFAR-10_Blended_2026-12-16_09:33:12/ckpt_epoch_100.pth" '
        "--data_dir {} --preprocessing badnets --target_label {}".format(
            args.output, args.target_label)
    )


if __name__ == "__main__":
    main()