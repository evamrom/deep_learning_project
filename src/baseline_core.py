"""
Core training utilities for baseline ResNet-18/CIFAR-10.
Extracted from notebooks/resnet18_cifar10.ipynb for reuse.

Supports two modes via pruning_method:
  None           → plain baseline (no warmup, no pruning)
  'forget-based' → warmup phase + forget pruning + optional replay
"""
from __future__ import annotations

import random
import time
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms

# ── Constants ─────────────────────────────────────────────────────────────────
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2023, 0.1994, 0.2010)
TRAIN_SIZE   = 45_000
VAL_SIZE     = 5_000


# ── Reproducibility ───────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ── Dataset helpers ───────────────────────────────────────────────────────────

class IndexedDataset(torch.utils.data.Dataset):
    """Wraps a dataset to prepend the sample index: yields (idx, image, label)."""
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        return idx, img, label


def stratified_train_val_split(targets, val_size, seed):
    """Returns (train_indices, val_indices) with val_size//n_classes samples per class."""
    targets = np.array(targets)
    classes = np.unique(targets)
    n_val_per_class = val_size // len(classes)
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for cls in classes:
        idx = np.where(targets == cls)[0]
        rng.shuffle(idx)
        val_idx.extend(idx[:n_val_per_class].tolist())
        train_idx.extend(idx[n_val_per_class:].tolist())
    return train_idx, val_idx


def setup_data(data_root: str, batch_size: int, num_workers: int,
               seed: int = 42, pruning_method=None):
    """
    Load CIFAR-10, create stratified 45k/5k train/val split.

    Returns
    -------
    indexed_train_dataset : IndexedDataset
    val_loader            : DataLoader
    test_loader           : DataLoader
    train_loader          : DataLoader  (IndexedDataset if pruning, plain Subset if baseline)
    """
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    full_train_aug   = torchvision.datasets.CIFAR10(root=data_root, train=True,  download=True,  transform=train_transform)
    full_train_clean = torchvision.datasets.CIFAR10(root=data_root, train=True,  download=False, transform=test_transform)
    test_dataset     = torchvision.datasets.CIFAR10(root=data_root, train=False, download=False, transform=test_transform)

    train_indices, val_indices = stratified_train_val_split(
        full_train_aug.targets, val_size=VAL_SIZE, seed=seed,
    )

    train_dataset = torch.utils.data.Subset(full_train_aug,   train_indices)
    val_dataset   = torch.utils.data.Subset(full_train_clean, val_indices)

    indexed_train_dataset = IndexedDataset(train_dataset)

    _train_source = indexed_train_dataset if pruning_method is not None else train_dataset
    train_loader = torch.utils.data.DataLoader(
        _train_source, batch_size=batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=True,
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=True,
    )

    return indexed_train_dataset, val_loader, test_loader, train_loader


# ── Model ─────────────────────────────────────────────────────────────────────

def build_cifar_resnet18(num_classes: int = 10) -> nn.Module:
    """ResNet-18 adapted for CIFAR-10's 32×32 inputs."""
    model = models.resnet18(weights=None)
    model.conv1  = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc     = nn.Linear(512, num_classes)
    return model


def compute_flops_per_sample() -> float:
    """Return FLOPs for one training sample (forward + backward ≈ 3× forward MACs)."""
    try:
        from thop import profile as thop_profile
        _model = build_cifar_resnet18().cpu()
        _dummy = torch.randn(1, 3, 32, 32)
        macs, _ = thop_profile(_model, inputs=(_dummy,), verbose=False)
        del _model, _dummy
        return macs * 2 * 3
    except ImportError:
        return 560_000_000 * 3


# ── Training utilities ────────────────────────────────────────────────────────

def train_epoch(model, loader, criterion, optimizer, device):
    """
    Run one training epoch.

    Returns: (avg_loss, samples_seen, correctness)
      correctness : {idx: bool} — empty when loader yields no indices (baseline mode)
    """
    model.train()
    total_loss   = 0.0
    samples_seen = 0
    correctness  = {}

    for batch in loader:
        if len(batch) == 3:
            idxs, inputs, targets = batch
        else:
            idxs, inputs, targets = None, batch[0], batch[1]

        inputs  = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss    = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        total_loss   += loss.item() * inputs.size(0)
        samples_seen += inputs.size(0)

        if idxs is not None:
            _, predicted = outputs.detach().max(1)
            correct_mask = predicted.eq(targets)
            for i, idx in enumerate(idxs.tolist()):
                correctness[idx] = correct_mask[i].item()

    return total_loss / samples_seen, samples_seen, correctness


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    """Evaluate accuracy on loader. Returns accuracy (%)."""
    model.eval()
    correct = total = 0
    for inputs, targets in loader:
        inputs  = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        _, predicted = model(inputs).max(1)
        correct += predicted.eq(targets).sum().item()
        total   += targets.size(0)
    return 100.0 * correct / total


def kneedle_detect(losses, sensitivity=1.0):
    """Detect knee in a 1-D loss curve. Returns 0-based index or None."""
    if len(losses) < 3:
        return None
    y_norm = np.array(losses)
    y_norm = (y_norm - y_norm.min()) / (y_norm.max() - y_norm.min() + 1e-12)
    line   = np.linspace(y_norm[0], y_norm[-1], len(y_norm))
    diff   = y_norm - line
    if diff.max() < sensitivity * diff.std():
        return None
    return int(np.argmax(diff))


@torch.no_grad()
def probe_sleep_set(model, sleep_indices, indexed_dataset, device,
                    batch_size, num_workers, probe_fraction):
    """Probe a fraction of the sleep set; return (wake_indices, n_probed)."""
    if not sleep_indices or probe_fraction <= 0:
        return [], 0
    n_probe   = max(1, int(len(sleep_indices) * probe_fraction))
    probe_idx = random.sample(sleep_indices, n_probe)
    probe_ds  = torch.utils.data.Subset(indexed_dataset, probe_idx)
    probe_loader = torch.utils.data.DataLoader(
        probe_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    model.eval()
    wake = []
    for idxs, inputs, targets in probe_loader:
        inputs  = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        _, predicted = model(inputs).max(1)
        wrong = ~predicted.eq(targets)
        for i, idx in enumerate(idxs.tolist()):
            if wrong[i].item():
                wake.append(idx)
    return wake, n_probe


# ── Main training loop ────────────────────────────────────────────────────────

def train(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    num_epochs,
    flops_per_sample,
    accuracy_thresholds,
    device,
    early_stopping_patience  = 5,
    early_stopping_min_acc   = 90.0,
    pruning_method           = None,       # None | 'forget-based'
    replay                   = False,
    warmup_mode              = 'accuracy',
    warmup_acc_threshold     = 80.0,
    forget_patience_override = None,       # None → dynamic (= warmup length)
    max_prune_fraction       = 0.10,
    replay_probe_fraction    = 0.10,
    batch_size               = 128,
    num_workers              = 2,
    indexed_train_dataset    = None,
):
    """
    Unified training loop.

    pruning_method=None           → plain baseline (no warmup, no pruning)
    pruning_method='forget-based' → warmup phase + forget pruning + optional replay

    Returns: (epoch_results, threshold_log, best_model_state, warmup_end_epoch)
      epoch_results: list of dicts with keys:
        epoch, phase, train_loss, val_acc, cum_tflops, lr, elapsed_s
        + when pruning: n_active, n_sleep, n_pruned, n_woken
    """
    results              = []
    threshold_log        = {}
    remaining_thresholds = sorted(accuracy_thresholds)
    cumulative_flops     = 0.0
    best_val_acc         = 0.0
    best_model_state     = None
    epochs_no_improve    = 0
    warmup_end_epoch     = None

    pruning_active  = pruning_method is not None
    phase           = 'warmup' if pruning_active else 'main'
    loss_history    = []
    forget_patience = None
    consec_correct  = {}
    sleep_set       = set()
    active_set      = set(range(len(indexed_train_dataset))) if pruning_active else None
    current_loader  = train_loader

    if pruning_active:
        hdr = '%4s  %6s  %8s  %7s  %10s  %8s  %7s  %5s  %8s' % (
            'Ep', 'Phase', 'Loss', 'Val%', 'TFLOPs', 'Active', 'Sleep', 'Wake', 'LR')
    else:
        hdr = '%4s  %8s  %7s  %8s  %8s' % ('Ep', 'Loss', 'Val%', 'TFLOPs', 'LR')
    print(hdr)
    print('─' * len(hdr))
    if early_stopping_min_acc > 0:
        print(f'  [Early stopping arms after val_acc >= {early_stopping_min_acc}%,'
              f' patience = {early_stopping_patience}]\n')

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        if pruning_active:
            epoch_ds = torch.utils.data.Subset(indexed_train_dataset, list(active_set))
            current_loader = torch.utils.data.DataLoader(
                epoch_ds, batch_size=batch_size, shuffle=True,
                num_workers=num_workers, pin_memory=True,
            )

        avg_loss, samples_seen, correctness = train_epoch(
            model, current_loader, criterion, optimizer, device,
        )
        cumulative_flops += samples_seen * flops_per_sample

        val_acc = evaluate(model, val_loader, device)
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        if val_acc > best_val_acc:
            best_val_acc      = val_acc
            best_model_state  = deepcopy(model.state_dict())
            epochs_no_improve = 0
        elif best_val_acc >= early_stopping_min_acc:
            epochs_no_improve += 1

        if pruning_active and phase == 'warmup':
            loss_history.append(avg_loss)
            ended = False
            if warmup_mode == 'accuracy':
                ended = val_acc >= warmup_acc_threshold
            elif warmup_mode == 'kneedle':
                knee  = kneedle_detect(loss_history)
                ended = knee is not None and knee < epoch - 1
            elif warmup_mode == 'fixed':
                ended = epoch >= int(warmup_acc_threshold)

            if ended:
                phase            = 'main'
                warmup_end_epoch = epoch
                forget_patience  = (forget_patience_override
                                    if forget_patience_override is not None
                                    else epoch)
                print(f'\n  ↳ Warmup ended at epoch {epoch}'
                      f'  (val acc {val_acc:.2f}%)'
                      f'  |  forget_patience = {forget_patience}\n')

        n_pruned = n_woken = 0

        if pruning_active and pruning_method == 'forget-based':
            for idx, is_correct in correctness.items():
                consec_correct[idx] = consec_correct.get(idx, 0) + 1 if is_correct else 0

        if pruning_active and phase == 'main' and pruning_method == 'forget-based':
            max_prune    = int(len(active_set) * max_prune_fraction)
            newly_asleep = [
                idx for idx in list(active_set)
                if consec_correct.get(idx, 0) >= forget_patience
            ][:max_prune]
            for idx in newly_asleep:
                active_set.discard(idx)
                sleep_set.add(idx)
                n_pruned += 1

            if replay and sleep_set:
                woken, n_probed = probe_sleep_set(
                    model, list(sleep_set), indexed_train_dataset, device,
                    batch_size, num_workers, replay_probe_fraction,
                )
                for idx in woken:
                    sleep_set.discard(idx)
                    active_set.add(idx)
                    consec_correct.pop(idx, None)
                n_woken = len(woken)
                cumulative_flops += n_probed * (flops_per_sample / 3)

        tflops = cumulative_flops / 1e12

        newly_crossed = [t for t in remaining_thresholds if val_acc >= t]
        for t in newly_crossed:
            threshold_log[t] = {'epoch': epoch, 'tflops': tflops}
            remaining_thresholds.remove(t)

        row = {
            'epoch':      epoch,
            'phase':      phase,
            'train_loss': avg_loss,
            'val_acc':    val_acc,
            'cum_tflops': tflops,
            'lr':         current_lr,
            'elapsed_s':  time.time() - t0,
        }
        if pruning_active:
            row.update({'n_active': len(active_set), 'n_sleep': len(sleep_set),
                        'n_pruned': n_pruned, 'n_woken': n_woken})
        results.append(row)

        markers = ''.join(f' ✓{t}%' for t in newly_crossed)
        star    = '★' if val_acc == best_val_acc else ' '
        if pruning_active:
            print(f'{epoch:>4}  {phase:>6}  {avg_loss:>8.4f}  {val_acc:>6.2f}%{star}'
                  f'  {tflops:>10.4f}T  {len(active_set):>8,}  {len(sleep_set):>7,}'
                  f'  {n_woken:>5}  {current_lr:>8.2e}{markers}')
        else:
            print(f'{epoch:>4}  {avg_loss:>8.4f}  {val_acc:>6.2f}%{star}'
                  f'  {tflops:>8.4f}T  {current_lr:>8.2e}{markers}')

        if epochs_no_improve >= early_stopping_patience:
            print(f'\n  Early stopping triggered after {early_stopping_patience} epochs without improvement.')
            break

    return results, threshold_log, best_model_state, warmup_end_epoch
