import argparse
import json
import os
import subprocess
import sys
import time
import types

ATTACKS = ['badnets', 'blended', 'issba', 'iad']
REPO = '/content/BackdoorBox'
SEED = 666
TARGET = 1
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.247, 0.243, 0.261)

parser = argparse.ArgumentParser()
parser.add_argument('--attack', choices=ATTACKS)
parser.add_argument('--smoke', action='store_true')
parser.add_argument('--out')
args = parser.parse_args()

drive = '/content/drive/MyDrive'
out = args.out or (drive + '/backdoor_models' if os.path.isdir(drive) else '/content/backdoor_models')
if args.smoke:
    out = '/content/smoke'
os.makedirs(out, exist_ok=True)

if not args.attack:
    if not os.path.isdir(REPO):
        subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/THUYimingLi/BackdoorBox', REPO], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'lpips'], check=True)
    import torchvision
    for train in (True, False):
        torchvision.datasets.CIFAR10('/content/datasets', train=train, download=True)
    print('CIFAR-10 ready. Saving to', out, flush=True)
    failed = []
    for name in ATTACKS:
        done = os.path.join(out, name + '.done')
        if os.path.exists(done):
            print(name, 'already trained, skipping')
            continue
        print('=====', name, '=====', flush=True)
        command = [sys.executable, '-u', os.path.abspath(__file__), '--attack', name, '--out', out]
        if args.smoke:
            command.append('--smoke')
        with open(os.path.join(out, name + '.out'), 'w') as stream:
            code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT).returncode
        if code:
            failed.append(name)
            print(name, 'FAILED with code', code)
            print(open(os.path.join(out, name + '.out')).read()[-3000:])
        else:
            open(done, 'w').close()
            print(name, 'finished', flush=True)
    print('Failed:', failed or 'none')
    sys.exit(bool(failed))

for package, folder in (('core', 'core'), ('core.attacks', 'core/attacks')):
    module = types.ModuleType(package)
    module.__path__ = [os.path.join(REPO, folder)]
    sys.modules[package] = module

import importlib
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms as T
from torchvision.datasets import CIFAR10

torch.manual_seed(SEED)
np.random.seed(SEED)
name = args.attack
smoke = args.smoke
ResNet = importlib.import_module('core.models.resnet').ResNet


def cifar(train, steps):
    data = CIFAR10('/content/datasets', train=train, transform=T.Compose(steps), download=True)
    if smoke:
        data.data = data.data[:256]
        data.targets = data.targets[:256]
    return data


def schedule(**extra):
    base = {
        'device': 'GPU', 'GPU_num': 1, 'benign_training': False, 'batch_size': 128, 'num_workers': 2,
        'lr': 0.1, 'momentum': 0.9, 'weight_decay': 5e-4, 'gamma': 0.1,
        'log_iteration_interval': 100, 'test_epoch_interval': 1 if smoke else 5,
        'save_epoch_interval': 1 if smoke else 5, 'save_dir': out, 'experiment_name': name,
    }
    base.update(extra)
    return base


common = dict(loss=nn.CrossEntropyLoss(), y_target=TARGET, seed=SEED, deterministic=False)
started = time.time()

if name in ('badnets', 'blended'):
    pattern = torch.zeros((1, 32, 32), dtype=torch.uint8)
    pattern[0, -3:, -3:] = 255
    weight = torch.zeros((1, 32, 32), dtype=torch.float32)
    weight[0, -3:, -3:] = 1.0
    if name == 'blended':
        pattern = torch.from_numpy(np.random.RandomState(SEED).randint(0, 256, (1, 32, 32)).astype(np.uint8))
        weight = torch.full((1, 32, 32), 0.1)
    torch.save({'pattern': pattern, 'weight': weight, 'target': TARGET}, os.path.join(out, name + '_trigger.pt'))
    normalize = [T.ToTensor(), T.Normalize(MEAN, STD)]
    cls = getattr(importlib.import_module('core.attacks.' + ('BadNets' if name == 'badnets' else 'Blended')),
                  'BadNets' if name == 'badnets' else 'Blended')
    attack = cls(train_dataset=cifar(True, [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip()] + normalize),
                 test_dataset=cifar(False, normalize), model=ResNet(18), pattern=pattern, weight=weight,
                 poisoned_rate=0.05, **common)
    attack.train(schedule(schedule=[50, 75], epochs=1 if smoke else 100))
    torch.save(attack.get_model().state_dict(), os.path.join(out, name + '_resnet18.pth'))

elif name == 'issba':
    ISSBA = importlib.import_module('core.attacks.ISSBA').ISSBA

    class SavingISSBA(ISSBA):
        def get_img(self, path=None):
            pass

        def train_encoder_decoder(self, train_only=False):
            super().train_encoder_decoder(train_only)
            torch.save(self.encoder.state_dict(), os.path.join(out, 'issba_encoder.pth'))
            np.random.seed(SEED)
            np.save(os.path.join(out, 'issba_secret.npy'), np.random.binomial(1, .5, 20))
            np.random.seed(SEED)

    trainset = cifar(True, [T.ToTensor()])
    testset = cifar(False, [T.ToTensor()])

    class StegSet(torch.utils.data.Dataset):
        def __init__(self):
            self.images = np.concatenate([trainset.data, testset.data])
            self.secrets = np.random.binomial(1, .5, (len(self.images), 20)).astype(np.float32)

        def __len__(self):
            return len(self.images)

        def __getitem__(self, index):
            image = torch.from_numpy(self.images[index]).permute(2, 0, 1).float() / 255
            return image, torch.from_numpy(self.secrets[index])

    plan = schedule(schedule=[50, 75], epochs=1 if smoke else 100)
    attack = SavingISSBA(dataset_name='cifar10', train_dataset=trainset, test_dataset=testset,
                         train_steg_set=StegSet(), model=ResNet(18), poisoned_rate=0.05,
                         encoder_schedule={'secret_size': 20, 'enc_height': 32, 'enc_width': 32, 'enc_in_channel': 3,
                                           'enc_total_epoch': 1 if smoke else 20,
                                           'enc_secret_only_epoch': 0 if smoke else 2, 'enc_use_dis': False},
                         encoder=None, schedule=plan, **common)
    attack.train(schedule=plan)
    torch.save(attack.get_model().state_dict(), os.path.join(out, name + '_resnet18.pth'))

else:
    IAD = importlib.import_module('core.attacks.IAD').IAD
    normalize = [T.ToTensor(), T.Normalize(MEAN, STD)]
    augment = [T.RandomCrop(32, padding=5), T.RandomRotation(10), T.RandomHorizontalFlip()] + normalize
    plan = schedule(lr=0.01, milestones=[45, 65], lr_G=0.01, betas_G=(0.5, 0.9), milestones_G=[45, 65],
                    lr_M=0.01, betas_M=(0.5, 0.9), milestones_M=[10, 20], epochs_M=25,
                    epochs=26 if smoke else 100, **{'lambda': 0.1, 'lambda_G': 0.1, 'lambda_M': 0.1})
    attack = IAD(dataset_name='cifar10', train_dataset=cifar(True, augment), test_dataset=cifar(False, normalize),
                 train_dataset1=cifar(True, augment), test_dataset1=cifar(False, normalize), model=ResNet(18),
                 poisoned_rate=0.1, cross_rate=0.1, lambda_div=1, lambda_norm=100, mask_density=0.032,
                 EPSILON=1e-7, schedule=plan, **common)
    attack.train()
    torch.save({'model': attack.model.state_dict(), 'modelG': attack.modelG.state_dict(),
                'modelM': attack.modelM.state_dict(), 'target': TARGET}, os.path.join(out, 'iad_resnet18.pth'))

with open(os.path.join(out, name + '_info.json'), 'w') as stream:
    json.dump({'attack': name, 'seed': SEED, 'target': TARGET, 'seconds': time.time() - started}, stream)
