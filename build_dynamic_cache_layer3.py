import argparse
import sys
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parent
BEATRIX_DIR = PROJECT_ROOT / "defenses" / "Beatrix"

sys.path.insert(0, str(BEATRIX_DIR))
sys.path.insert(1, str(PROJECT_ROOT))

import config

from dataloader import get_dataloader
from networks.models import Generator
from classifier_models import PreActResNet18

from Beatrix import create_bd


DATASET = "cifar10"
ATTACK_MODE = "all2one"

CIFAR10_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def main():

    parser = argparse.ArgumentParser(
        description="Build a Beatrix cache for the all2one dynamic attack."
    )
    parser.add_argument("--target_label", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=10000,
                        help="Test images to use in total (half clean, half backdoored).")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--clean_classifier", default=None,
                        help="Optional checkpoint whose netC replaces the attacked "
                             "classifier (clean-model control).")
    parser.add_argument("--output", default="evidence/dynamic_all2one_target0_layer4.pt")
    cli = parser.parse_args()
    torch.manual_seed(0)

    target = cli.target_label

    # ---------------- BUILD THE PROJECT'S OWN ARGUMENTS ----------------
    opt_args = [
        "--dataset", DATASET,
        "--attack_mode", ATTACK_MODE,
        "--target_label", str(target),
        "--device", cli.device,
        "--gpu", "0",
        "--batchsize", str(cli.batch_size),
        "--num_workers", "0",
        "--data_root", str(PROJECT_ROOT / "data"),
        "--checkpoints", str(PROJECT_ROOT / "checkpoints"),
        "--temps", str(PROJECT_ROOT / "temps"),
    ]

    opt = config.get_arguments().parse_args(opt_args)

    opt.num_classes = 10
    opt.input_height = 32
    opt.input_width = 32
    opt.input_channel = 3

    device = cli.device

    # ---------------- LOAD CHECKPOINT ----------------
    checkpoint_path = (
        PROJECT_ROOT / "checkpoints" / DATASET / ATTACK_MODE
        / "target_{}".format(target)
        / "{}_{}_ckpt.pth.tar".format(ATTACK_MODE, DATASET)
    )

    print()
    print("=" * 70)
    print("DYNAMIC ATTACK CACHE")
    print("=" * 70)
    print("Checkpoint   :", checkpoint_path)
    print("Target class :", target, "({})".format(CIFAR10_NAMES[target]))
    print("Device       :", device)

    if not checkpoint_path.exists():
        raise FileNotFoundError("Checkpoint not found: {}".format(checkpoint_path))

    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # ---------------- CLASSIFIER ----------------
    netC = PreActResNet18(num_classes=10).to(device)

    if cli.clean_classifier:

        clean_state = torch.load(
            cli.clean_classifier, map_location=device, weights_only=False
        )
        netC.load_state_dict(clean_state["netC"])
        print("Classifier   : CLEAN model from", cli.clean_classifier)

    else:

        netC.load_state_dict(state_dict["netC"])
        print("Classifier   : attacked model from the all2one checkpoint")

    netC.eval()

    for p in netC.parameters():
        p.requires_grad = False

    # ---------------- TRIGGER GENERATORS ----------------
    netG = Generator(opt)
    netG.load_state_dict(state_dict["netG"])
    netG.to(device)
    netG.eval()

    for p in netG.parameters():
        p.requires_grad = False

    netM = Generator(opt, out_channels=1)
    netM.load_state_dict(state_dict["netM"])
    netM.to(device)
    netM.eval()

    for p in netM.parameters():
        p.requires_grad = False

    # ---------------- DATA ----------------
    test_loader = get_dataloader(opt, train=False)

    print("Batches      :", len(test_loader))

    # ---------------- FEATURE HOOK ----------------
    storage = {}

    def hook_fn(module, module_input, module_output):
        storage["features"] = module_input[0].detach().cpu()

    hook = netC.layer4.register_forward_hook(hook_fn)

    clean_f, clean_l, clean_p = [], [], []
    bd_f, bd_l, bd_p = [], [], []

    half = cli.max_samples // 2
    seen = 0

    print()
    print("Extracting features...")

    with torch.no_grad():

        for images, labels in test_loader:

            if seen >= cli.max_samples:
                break

            images = images.to(device)
            labels = labels.to(device)

            if seen < half:

                # ---------- CLEAN HALF ----------
                storage.clear()
                out = netC(images)

                clean_f.append(storage["features"])
                clean_l.append(labels.cpu())
                clean_p.append(torch.argmax(out, dim=1).cpu())

            else:

                # ---------- BACKDOORED HALF ----------
                keep = labels != target

                if keep.sum().item() > 0:

                    imgs = images[keep]
                    labs = labels[keep]

                    bd_images, _, _, _ = create_bd(imgs, labs, netG, netM, opt)

                    storage.clear()
                    out = netC(bd_images)

                    bd_f.append(storage["features"])
                    bd_l.append(labs.cpu())
                    bd_p.append(torch.argmax(out, dim=1).cpu())

            seen += images.shape[0]

    hook.remove()

    clean_f = torch.cat(clean_f, dim=0).float()
    clean_l = torch.cat(clean_l, dim=0).long()
    clean_p = torch.cat(clean_p, dim=0).long()

    bd_f = torch.cat(bd_f, dim=0).float()
    bd_l = torch.cat(bd_l, dim=0).long()
    bd_p = torch.cat(bd_p, dim=0).long()

    ca = float((clean_p == clean_l).float().mean().item() * 100)
    asr = float((bd_p == target).float().mean().item() * 100)

    print()
    print("=" * 70)
    print("Clean feature shape      :", tuple(clean_f.shape))
    print("Backdoor feature shape   :", tuple(bd_f.shape))
    print("Clean accuracy (CA)      : {:.2f}%".format(ca))
    print("Attack success rate (ASR): {:.2f}%  (non-target images only)".format(asr))
    print("=" * 70)

    if asr < 50 and not cli.clean_classifier:
        print("WARNING: ASR is low. Beatrix would have no backdoor to find.")

    # ---------------- SAVE ----------------
    out_path = Path(cli.output)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    cache = {
        "clean_features": clean_f,
        "backdoor_features": bd_f,
        "clean_labels": clean_l,
        "backdoor_labels": bd_l,
        "clean_predictions": clean_p,
        "backdoor_predictions": bd_p,
        "class_names": CIFAR10_NAMES,
        "meta": {
            "checkpoint": str(checkpoint_path),
            "clean_classifier": cli.clean_classifier,
            "hook_layer": "layer4_input",
            "target_label": target,
            "attack": "dynamic (input-aware), project all2one checkpoint",
            "clean_accuracy": ca,
            "attack_success_rate": asr,
        },
    }

    torch.save(cache, out_path)

    print()
    print("Saved:", out_path)


if __name__ == "__main__":
    main()