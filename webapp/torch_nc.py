import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_triggers import iad_trigger, issba_trigger

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.247, 0.243, 0.261)


class BasicBlock(nn.Module):
    def __init__(self, inp, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(inp, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or inp != planes:
            self.shortcut = nn.Sequential(nn.Conv2d(inp, planes, 1, stride, bias=False), nn.BatchNorm2d(planes))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet18(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        layers = []
        inp = 64
        for planes, stride in ((64, 1), (128, 2), (256, 2), (512, 2)):
            layers.append(nn.Sequential(BasicBlock(inp, planes, stride), BasicBlock(planes, planes, 1)))
            inp = planes
        self.layer1, self.layer2, self.layer3, self.layer4 = layers
        self.linear = nn.Linear(512, num_classes)

    def features(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
        return F.avg_pool2d(out, 4).flatten(1)

    def forward(self, x):
        return self.linear(self.features(x))


class PixelModel(nn.Module):
    def __init__(self, net, mean=MEAN, std=STD):
        super().__init__()
        self.net = net
        self.register_buffer('mean', torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))

    def features(self, x):
        return self.net.features((x - self.mean) / self.std)

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def load_torch_model(path, device):
    obj = torch.load(path, map_location='cpu', weights_only=False)
    target = None
    if isinstance(obj, dict) and 'model' in obj and isinstance(obj['model'], dict):
        target = obj.get('target')
        obj = obj['model']
    if isinstance(obj, nn.Module):
        net = obj
    else:
        state = {(k[7:] if k.startswith('module.') else k): v for k, v in obj.items()}
        net = ResNet18(state['linear.weight'].shape[0])
        net.load_state_dict(state)
    model = PixelModel(net).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, target


def ground_truth(model_path, embedded_target):
    folder, file = os.path.split(model_path)
    attack = file.split('_')[0]
    trigger, problem = None, 'no trigger file for this model'
    target = embedded_target
    trigger_file = os.path.join(folder, attack + '_trigger.pt')
    if os.path.exists(trigger_file):
        info = torch.load(trigger_file, map_location='cpu', weights_only=False)
        pattern, weight = info['pattern'].float() / 255.0, info['weight'].float()
        trigger = lambda x: stamp(x, pattern[None] if pattern.dim() == 3 else pattern, weight[None])
        target = info.get('target', target)
    elif attack == 'issba':
        trigger, problem = issba_trigger(model_path)
    elif attack == 'iad':
        trigger, problem = iad_trigger(model_path, MEAN, STD)
    if target is None and attack in ('issba', 'iad'):
        target = 1
    return target, trigger, problem


def to_tensor(X):
    X = np.asarray(X, dtype='float32')
    if X.max() > 1.5:
        X = X / 255.0
    return torch.from_numpy(np.ascontiguousarray(X.transpose(0, 3, 1, 2)))


def stamp(x, pattern, weight):
    return (1 - weight) * x + weight * pattern


@torch.no_grad()
def predict(fn, X, device, batch=256):
    out = []
    for i in range(0, len(X), batch):
        out.append(fn(X[i:i + batch].to(device)).cpu())
    return torch.cat(out)


def reverse_trigger(model, X, target, steps, batch_size, lr, init_cost, patience, cost_multiplier, threshold, device, window=20):
    n, c, h, w = X.shape
    mask_p = torch.atanh((torch.rand(1, 1, h, w) * 2 - 1).clamp(-0.999, 0.999)).to(device).requires_grad_(True)
    pattern_p = torch.atanh((torch.rand(1, c, h, w) * 2 - 1).clamp(-0.999, 0.999)).to(device).requires_grad_(True)
    opt = torch.optim.Adam([mask_p, pattern_p], lr=lr, betas=(0.5, 0.9))
    goal = torch.full((batch_size,), int(target), dtype=torch.long, device=device)
    cost = init_cost
    up = down = stale = 0
    best = None
    best_l1 = float('inf')
    wins = hits = 0
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (batch_size,))
        xb = X[idx].to(device)
        mask = torch.tanh(mask_p) / 2 + 0.5
        pattern = torch.tanh(pattern_p) / 2 + 0.5
        logits = model((1 - mask) * xb + mask * pattern)
        l1 = mask.sum()
        loss = F.cross_entropy(logits, goal) + cost * l1
        opt.zero_grad()
        loss.backward()
        opt.step()
        hits += (logits.argmax(1) == goal).float().mean().item()
        wins += 1
        if step % window:
            continue
        acc = hits / wins
        wins = hits = 0
        with torch.no_grad():
            mask = torch.tanh(mask_p) / 2 + 0.5
            pattern = torch.tanh(pattern_p) / 2 + 0.5
            l1v = mask.sum().item()
        if acc >= threshold and l1v < best_l1:
            best_l1 = l1v
            best = (pattern[0].detach().permute(1, 2, 0).cpu().numpy(), mask[0, 0].detach().cpu().numpy())
            stale = 0
        else:
            stale += 1
        if acc >= threshold:
            up, down = up + 1, 0
            if up >= patience:
                cost *= cost_multiplier
                up = 0
        else:
            down, up = down + 1, 0
            if down >= patience:
                cost /= cost_multiplier ** 1.5
                down = 0
        if best is not None and stale >= 5 * patience:
            break
    if best is None:
        best = (pattern[0].detach().permute(1, 2, 0).cpu().numpy(), mask[0, 0].detach().cpu().numpy())
    return best[0], best[1]


def filter_metrics(model, X_calib, X_clean, X_trig, reversed_trigger, device, target_fpr=0.05):
    from pipeline import binary_metrics
    actual = np.r_[np.zeros(len(X_clean), bool), np.ones(len(X_trig), bool)]
    predicted = np.zeros(len(actual), bool)
    if reversed_trigger is not None:
        pattern, mask = reversed_trigger
        pattern = torch.from_numpy(pattern).permute(2, 0, 1)[None].float()
        mask = torch.from_numpy(mask)[None, None].float()
        clean = predict(model.features, X_calib, device).numpy()
        stamped = predict(model.features, stamp(X_calib, pattern, mask), device).numpy()
        top = np.argsort(stamped.mean(0) - clean.mean(0))[::-1][:max(1, int(round(0.01 * clean.shape[1])))]
        threshold = np.percentile(clean[:, top].mean(1), 100 * (1 - target_fpr))
        feats = predict(model.features, torch.cat([X_clean, X_trig]), device).numpy()
        predicted = feats[:, top].mean(1) > threshold
    return binary_metrics(actual, predicted)


def run_detection_torch(model_path, dataset_path, run_id, steps=1000, batch_size=32, lr=0.1, init_cost=1e-3,
                        patience=5, cost_multiplier=2, attack_succ_threshold=0.99, labels_to_scan=None,
                        true_backdoor_labels=None, log=None, progress=None, fast=False, **_):
    import pipeline
    log = log or (lambda m: None)
    progress = progress or (lambda d, t, s: None)
    started = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log('PyTorch device: %s' % device)
    window = 20
    if fast:
        steps, batch_size, patience, window = min(steps, 200), min(batch_size, 16), 3, 10
        init_cost = max(init_cost, 0.01)
        if device.type == 'cpu':
            torch.set_num_threads(os.cpu_count())
        log('Fast mode: %d steps per label, batch size %d, all classes scanned' % (steps, batch_size))

    result_dir = os.path.join(pipeline.RESULTS_DIR, run_id)
    os.makedirs(result_dir, exist_ok=True)

    log('Loading dataset %s' % dataset_path)
    data = pipeline._load_keys(dataset_path, ['X_test', 'Y_test'])
    X_all = to_tensor(data['X_test'])
    Y_all = np.asarray(data['Y_test'])
    order = np.random.RandomState(0).permutation(len(X_all))
    half = len(order) // 2
    X_eval, Y_eval = X_all[order[half:]], Y_all[order[half:]]
    X_test = X_all[order[:half]]
    num_classes = Y_all.shape[1]

    log('Loading model %s' % model_path)
    model, embedded_target = load_torch_model(model_path, device)
    if fast:
        model = model.to(memory_format=torch.channels_last)
    out_classes = model.net.linear.out_features
    if out_classes != num_classes:
        raise ValueError('model has %d classes but dataset has %d' % (out_classes, num_classes))

    target, trigger, trigger_problem = ground_truth(model_path, embedded_target)
    auto_meta_used = False
    if not true_backdoor_labels and target is not None:
        true_backdoor_labels = [int(target)]
        auto_meta_used = True
        log('Auto-loaded ground-truth backdoored label(s) from model files: %s' % true_backdoor_labels)

    clean_acc = float((predict(model, X_eval, device).argmax(1).numpy() == Y_eval.argmax(1)).mean())
    log('Clean accuracy on evaluation half: %.4f' % clean_acc)

    target_list = sorted(set(int(t) for t in labels_to_scan)) if labels_to_scan else list(range(num_classes))
    log('Scanning %d of %d classes: %s' % (len(target_list), num_classes, target_list))
    if len(target_list) < num_classes:
        log('WARNING: Neural Cleanse requires every class; a subset gives an unreliable anomaly index.')

    l1_norms, per_label, reversed_triggers = [], [], {}
    for i, y_target in enumerate(target_list):
        log('Reverse-engineering trigger for label %d (%d/%d) ...' % (y_target, i + 1, len(target_list)))
        with torch.enable_grad():
            pattern, mask = reverse_trigger(model, X_test, y_target, steps, batch_size, lr, init_cost, patience,
                                            cost_multiplier, attack_succ_threshold, device, window)
        pattern255 = pattern * 255.0
        l1_norm = float(np.sum(np.abs(mask)))
        l1_norms.append(l1_norm)
        reversed_triggers[int(y_target)] = (pattern, mask)
        names = {k: 'label_%d_%s.png' % (y_target, k) for k in ('pattern', 'mask', 'fusion')}
        pipeline.utils_backdoor.dump_image(pattern255, os.path.join(result_dir, names['pattern']), 'png')
        pipeline.utils_backdoor.dump_image(np.expand_dims(mask, axis=2) * 255,
                                           os.path.join(result_dir, names['mask']), 'png')
        pipeline.utils_backdoor.dump_image(np.multiply(pattern255, np.expand_dims(mask, axis=2)),
                                           os.path.join(result_dir, names['fusion']), 'png')
        per_label.append({'label': int(y_target), 'l1_norm': l1_norm,
                          'pattern_img': '%s/%s' % (run_id, names['pattern']),
                          'mask_img': '%s/%s' % (run_id, names['mask']),
                          'fusion_img': '%s/%s' % (run_id, names['fusion'])})
        progress(i + 1, len(target_list), 'detecting')

    log('Running MAD outlier detection over %d scanned labels...' % len(target_list))
    labels = [p['label'] for p in per_label]
    outlier = pipeline.outlier_detection(l1_norms, labels)
    flagged = set(f['label'] for f in outlier['flagged'])
    for p in per_label:
        p['flagged'] = p['label'] in flagged
    log('Detection complete. %d label(s) flagged as likely backdoored: %s' %
        (len(outlier['flagged']), [f['label'] for f in outlier['flagged']]))

    filter_result = None
    asr = None
    if true_backdoor_labels and trigger is not None:
        triggered = trigger(X_eval)
        non_target = Y_eval.argmax(1) != int(true_backdoor_labels[0])
        preds = predict(model, triggered, device).argmax(1).numpy()
        asr = float((preds[non_target] == int(true_backdoor_labels[0])).mean())
        log('Attack success rate: %.4f' % asr)
        rev = reversed_triggers[outlier['flagged'][0]['label']] if outlier['flagged'] else None
        if rev is None:
            log('No label flagged: Neural Cleanse judges the model clean, so no input is filtered.')
        filter_result = filter_metrics(model, X_test, X_eval, triggered, rev, device)
    elif true_backdoor_labels:
        log('Input-filter metrics are N/A: %s' % trigger_problem)

    elapsed = time.time() - started
    log('Detection time: %.2f sec' % elapsed)
    metrics = None
    if filter_result:
        metrics = filter_result
        metrics['detection_time_sec'] = float(elapsed)
        metrics['peak_memory_mb'] = None
        metrics['trigger_type'] = os.path.basename(model_path).split('_')[0]
        log('Accuracy=%.4f Precision=%.4f Recall=%.4f F1=%.4f FPR=%.4f FNR=%.4f' %
            (metrics['accuracy'], metrics['precision'], metrics['recall'],
             metrics['f1_score'], metrics['fpr'], metrics['fnr']))

    return {
        'run_id': run_id, 'num_classes': int(num_classes), 'num_scanned': len(target_list),
        'per_label': per_label, 'outlier': outlier, 'detection_time_sec': float(elapsed),
        'peak_memory_mb': None, 'metrics': metrics,
        'clean_accuracy': clean_acc, 'attack_success_rate': asr, 'mode': 'fast' if fast else 'full',
        'true_backdoor_labels': list(true_backdoor_labels) if true_backdoor_labels else None,
        'ground_truth_source': 'training_metadata' if auto_meta_used else ('user_provided' if metrics else None),
    }
