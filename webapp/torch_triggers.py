import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IAD_MEAN = (0.4914, 0.4822, 0.4465)
IAD_STD = (0.247, 0.243, 0.261)


class Conv2dSame(nn.Module):
    def __init__(self, inp, out, kernel_size, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(inp, out, kernel_size, stride)
        left = (kernel_size - 1) // 2
        self.pad = (left, kernel_size - 1 - left) * 2

    def forward(self, x):
        return self.conv(F.pad(x, self.pad))


def same(inp, out, kernel_size, stride=1):
    return nn.Sequential(Conv2dSame(inp, out, kernel_size, stride), nn.ReLU())


class StegaStampEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.secret_dense = nn.Sequential(nn.Linear(20, 3072), nn.ReLU())
        self.conv1 = same(6, 32, 3)
        self.conv2 = same(32, 32, 3, 2)
        self.conv3 = same(32, 64, 3, 2)
        self.conv4 = same(64, 128, 3, 2)
        self.conv5 = same(128, 256, 3, 2)
        self.up6 = same(256, 128, 2)
        self.conv6 = same(256, 128, 3)
        self.up7 = same(128, 64, 2)
        self.conv7 = same(128, 64, 3)
        self.up8 = same(64, 32, 2)
        self.conv8 = same(64, 32, 3)
        self.up9 = same(32, 32, 2)
        self.conv9 = same(70, 32, 3)
        self.residual = nn.Sequential(Conv2dSame(32, 3, 1))

    def forward(self, secret, image):
        secret = self.secret_dense(secret - 0.5).reshape(-1, 3, 32, 32)
        inputs = torch.cat([secret, image - 0.5], 1)
        c1 = self.conv1(inputs)
        c2 = self.conv2(c1)
        c3 = self.conv3(c2)
        c4 = self.conv4(c3)
        c5 = self.conv5(c4)

        def up(x):
            return F.interpolate(x, scale_factor=2, mode='nearest')

        c6 = self.conv6(torch.cat([c4, self.up6(up(c5))], 1))
        c7 = self.conv7(torch.cat([c3, self.up7(up(c6))], 1))
        c8 = self.conv8(torch.cat([c2, self.up8(up(c7))], 1))
        return self.residual(self.conv9(torch.cat([c1, self.up9(up(c8)), inputs], 1)))


class Block(nn.Module):
    def __init__(self, inp, out, relu=True):
        super().__init__()
        self.conv2d = nn.Conv2d(inp, out, 3, 1, 1)
        self.batch_norm = nn.BatchNorm2d(out, eps=1e-5, momentum=0.05)
        if relu:
            self.relu = nn.ReLU()

    def forward(self, x):
        for module in self.children():
            x = module(x)
        return x


class Generator(nn.Module):
    def __init__(self, out_channels):
        super().__init__()
        layers = []
        current, following = 3, 32
        for step in range(3):
            layers.append(('convblock_down_%d' % (2 * step), Block(current, following)))
            layers.append(('convblock_down_%d' % (2 * step + 1), Block(following, following)))
            layers.append(('downsample_%d' % step, nn.MaxPool2d(2, 2)))
            if step < 2:
                current, following = following, following * 2
        layers.append(('convblock_middle', Block(following, following)))
        current, following = following, following // 2
        for step in range(3):
            layers.append(('upsample_%d' % step, nn.Upsample(scale_factor=2, mode='nearest')))
            layers.append(('convblock_up_%d' % (2 * step), Block(current, current)))
            layers.append(('convblock_up_%d' % (2 * step + 1), Block(current, following, relu=step < 2)))
            current, following = following, following // 2
            if step == 1:
                following = out_channels
        for name, layer in layers:
            self.add_module(name, layer)

    def forward(self, x):
        for module in self.children():
            x = module(x)
        return torch.tanh(x) / (2 + 1e-7) + 0.5


def batched(fn, x, batch=256):
    with torch.no_grad():
        return torch.cat([fn(x[i:i + batch]) for i in range(0, len(x), batch)])


def issba_trigger(model_path):
    folder = os.path.dirname(model_path)
    encoder_file = os.path.join(folder, 'issba_encoder.pth')
    secret_file = os.path.join(folder, 'issba_secret.npy')
    missing = [os.path.basename(f) for f in (encoder_file, secret_file) if not os.path.exists(f)]
    if missing:
        return None, 'missing %s' % ', '.join(missing)
    encoder = StegaStampEncoder()
    encoder.load_state_dict(torch.load(encoder_file, map_location='cpu', weights_only=False))
    encoder.eval()
    secret = torch.from_numpy(np.load(secret_file)).float().reshape(1, 20)

    def apply(x):
        return batched(lambda b: (b + encoder(secret.expand(len(b), -1), b)).clamp(0, 1), x)

    return apply, None


def iad_trigger(model_path, mean, std):
    state = torch.load(model_path, map_location='cpu', weights_only=False)
    if not isinstance(state, dict) or 'modelG' not in state or 'modelM' not in state:
        return None, 'model file has no modelG/modelM generator weights'
    pattern_net, mask_net = Generator(3), Generator(1)
    pattern_net.load_state_dict(state['modelG'])
    mask_net.load_state_dict(state['modelM'])
    pattern_net.eval()
    mask_net.eval()
    mean, std = (torch.tensor(v).view(1, 3, 1, 1) for v in (mean, std))
    iad_mean, iad_std = (torch.tensor(v).view(1, 3, 1, 1) for v in (IAD_MEAN, IAD_STD))

    def one(b):
        normal = (b - mean) / std
        pattern = (pattern_net(normal) - iad_mean) / iad_std
        mask = torch.tanh(mask_net(normal) * 20 - 10) / (2 + 1e-7) + 0.5
        return (normal + (pattern - normal) * mask) * std + mean

    return lambda x: batched(one, x), None
