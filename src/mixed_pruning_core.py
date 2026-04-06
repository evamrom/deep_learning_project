"""
Core training utilities for mixed-pruning ResNet-18/CIFAR-10.
Extracted from resnet18_cifar10_mixed_pruning.ipynb for reuse in hpsearch.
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


def setup_data(data_root: str, batch_size: int, num_workers: int, seed: int = 42):
    """
    Load CIFAR-10, create stratified 45k/5k train/val split.

    Returns
    -------
    indexed_train_dataset : IndexedDataset  (yields idx, img, label)
    val_loader            : DataLoader
    train_loader          : DataLoader (full active set, used for initial call)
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

    train_indices, val_indices = stratified_train_val_split(
        full_train_aug.targets, val_size=VAL_SIZE, seed=seed,
    )

    train_dataset = torch.utils.data.Subset(full_train_aug,   train_indices)
    val_dataset   = torch.utils.data.Subset(full_train_clean, val_indices)

    indexed_train_dataset = IndexedDataset(train_dataset)

    train_loader = torch.utils.data.DataLoader(
        indexed_train_dataset, batch_size=batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=True,
    )

    return indexed_train_dataset, val_loader, train_loader


# ── Model ─────────────────────────────────────────────────────────────────────

def build_cifar_resnet18(num_classes: int = 10) -> nn.Module:
    """ResNet-18 adapted for CIFAR-10's 32×32 inputs."""
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(512, num_classes)
    return model


def compute_flops_per_sample(device: torch.device) -> float:
    """Return FLOPs for one training sample (forward + backward ≈ 3× forward MACs)."""
    try:
        from thop import profile as thop_profile
        _model = build_cifar_resnet18().cpu()
        _dummy = torch.randn(1, 3, 32, 32)
        macs, _ = thop_profile(_model, inputs=(_dummy,), verbose=False)
        del _model, _dummy
        return macs * 2 * 3  # forward_flops * 3 ≈ train flops
    except ImportError:
        # Fallback: approximate FLOPs for ResNet-18 on 32×32
        return 560_000_000 * 3


# ── Training utilities ────────────────────────────────────────────────────────

def train_epoch(model, loader, criterion, optimizer, device,
                rescale_indices=None, rescale_factor=1.0, collect_softmax=False):
    """
    Run one training epoch.

    Returns: (avg_loss, samples_seen, correctness, per_sample_losses, softmax_scores)
    """
    model.train()
    total_loss        = 0.0
    samples_seen      = 0
    correctness       = {}
    per_sample_losses = {}
    softmax_scores    = {}
    criterion_per_sample = nn.CrossEntropyLoss(reduction='none')

    for batch in loader:
        if len(batch) == 3:
            idxs, inputs, targets = batch
        else:
            idxs, inputs, targets = None, batch[0], batch[1]

        inputs  = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs           = model(inputs)
        raw_sample_losses = criterion_per_sample(outputs, targets)

        sample_losses = raw_sample_losses
        if rescale_indices is not None and idxs is not None:
            scale = torch.ones(inputs.size(0), device=device)
            for i, idx in enumerate(idxs.tolist()):
                if idx in rescale_indices:
                    scale[i] = rescale_factor
            sample_losses = raw_sample_losses * scale

        loss = sample_losses.mean()
        loss.backward()
        optimizer.step()

        total_loss   += loss.item() * inputs.size(0)
        samples_seen += inputs.size(0)

        if idxs is not None:
            _, predicted = outputs.detach().max(1)
            correct_mask = predicted.eq(targets)
            raw_np       = raw_sample_losses.detach().cpu().numpy()
            for i, idx in enumerate(idxs.tolist()):
                correctness[idx]       = correct_mask[i].item()
                per_sample_losses[idx] = float(raw_np[i])

            if collect_softmax:
                probs         = torch.softmax(outputs.detach(), dim=1)
                correct_probs = probs[torch.arange(len(targets)), targets].cpu().numpy()
                for i, idx in enumerate(idxs.tolist()):
                    softmax_scores[idx] = float(correct_probs[i])

    return total_loss / samples_seen, samples_seen, correctness, per_sample_losses, softmax_scores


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
    warmup_mode              = 'accuracy',
    warmup_acc_threshold     = 80.0,
    mixed_mode               = 'and',
    active_pruning_methods   = None,
    max_prune_fraction       = 0.2,
    replay                   = True,
    replay_probe_fraction    = 0.10,
    forget_patience_override = None,
    prune_ratio              = 0.5,
    use_rescaling            = True,
    margin_threshold         = 0.95,
    batch_size               = 128,
    num_workers              = 2,
    indexed_train_dataset    = None,
):
    """
    Unified mixed-pruning training loop.

    Returns: (epoch_results, threshold_log, best_model_state, warmup_end_epoch)
      epoch_results: list of dicts with keys:
        epoch, phase, train_loss, val_acc, cum_tflops, lr,
        n_active, n_sleep, n_pruned, n_woken,
        n_votes_forget, n_votes_loss, n_votes_softmax, elapsed_s
    """
    if active_pruning_methods is None:
        active_pruning_methods = ['forget-based', 'loss-based', 'margin-based']

    n_train              = len(indexed_train_dataset)
    results              = []
    threshold_log        = {}
    remaining_thresholds = sorted(accuracy_thresholds)
    cumulative_flops     = 0.0
    best_val_acc         = 0.0
    best_model_state     = None
    epochs_no_improve    = 0
    warmup_end_epoch     = None
    phase                = 'warmup'
    loss_history         = []

    consec_correct     = {}
    forget_patience    = None
    loss_scores        = np.ones(n_train, dtype=np.float32)
    rescale_set        = set()
    rescale_factor     = 1.0 / (1.0 - prune_ratio) if use_rescaling else 1.0
    per_sample_softmax = {}
    sleep_set          = set()
    active_set         = set(range(n_train))

    methods_str = f"[{mixed_mode.upper()}] " + ' | '.join(active_pruning_methods)
    print(f'  Mixed pruning: {methods_str}')
    hdr = '%4s  %6s  %8s  %7s  %10s  %8s  %7s  %5s  %8s' % (
        'Ep', 'Phase', 'Loss', 'Val%', 'TFLOPs', 'Active', 'Sleep', 'Wake', 'LR')
    print(hdr)
    print('─' * len(hdr))
    if early_stopping_min_acc > 0:
        print(f'  [Early stopping arms after val_acc >= {early_stopping_min_acc}%,'
              f' patience = {early_stopping_patience}]\n')

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        epoch_ds = torch.utils.data.Subset(indexed_train_dataset, list(active_set))
        current_loader = torch.utils.data.DataLoader(
            epoch_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=True,
        )

        _rescale = (rescale_set
                    if phase == 'main'
                    and 'loss-based' in active_pruning_methods
                    and use_rescaling
                    and mixed_mode == 'or'
                    else None)

        needs_softmax = (phase == 'main' and 'margin-based' in active_pruning_methods)

        avg_loss, samples_seen, correctness, per_sample_losses, softmax_scores = train_epoch(
            model, current_loader, criterion, optimizer, device,
            rescale_indices=_rescale,
            rescale_factor=rescale_factor,
            collect_softmax=needs_softmax,
        )
        cumulative_flops += samples_seen * flops_per_sample

        if 'forget-based' in active_pruning_methods:
            for idx, is_correct in correctness.items():
                if is_correct:
                    consec_correct[idx] = consec_correct.get(idx, 0) + 1
                else:
                    consec_correct[idx] = 0

        if 'loss-based' in active_pruning_methods:
            for idx, loss_val in per_sample_losses.items():
                loss_scores[idx] = loss_val

        if 'margin-based' in active_pruning_methods:
            for idx, score in softmax_scores.items():
                per_sample_softmax[idx] = score

        val_acc = evaluate(model, val_loader, device)
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        if val_acc > best_val_acc:
            best_val_acc      = val_acc
            best_model_state  = deepcopy(model.state_dict())
            epochs_no_improve = 0
        elif best_val_acc >= early_stopping_min_acc:
            epochs_no_improve += 1

        if phase == 'warmup':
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
                                    else max(8, epoch))
                print(f'\n  ↳ Warmup ended at epoch {epoch}  (val acc {val_acc:.2f}%)')
                print(f'     forget_patience   = {forget_patience}')
                print(f'     prune_ratio       = {prune_ratio}  |  use_rescaling = {use_rescaling} (OR mode only)')
                print(f'     margin_threshold  = {margin_threshold}\n')

        n_pruned        = 0
        n_woken         = 0
        mean_score      = 0.0
        n_votes_forget  = 0
        n_votes_loss    = 0
        n_votes_softmax = 0

        if phase == 'main':
            max_prune    = int(len(active_set) * max_prune_fraction)
            newly_asleep = []

            votes = {idx: [] for idx in active_set}

            if 'forget-based' in active_pruning_methods:
                for idx in active_set:
                    v = consec_correct.get(idx, 0) >= forget_patience
                    votes[idx].append(v)
                    if v:
                        n_votes_forget += 1

            if 'loss-based' in active_pruning_methods:
                mean_score  = float(np.mean([loss_scores[i] for i in active_set]))
                rescale_set = set()
                for idx in active_set:
                    if loss_scores[idx] < mean_score:
                        if mixed_mode == 'and':
                            votes[idx].append(True)
                            n_votes_loss += 1
                        elif np.random.random() < prune_ratio:
                            votes[idx].append(True)
                            n_votes_loss += 1
                        else:
                            votes[idx].append(False)
                            rescale_set.add(idx)
                    else:
                        votes[idx].append(False)

            if 'margin-based' in active_pruning_methods:
                for idx in active_set:
                    v = per_sample_softmax.get(idx, 0.0) > margin_threshold
                    votes[idx].append(v)
                    if v:
                        n_votes_softmax += 1

            for idx in list(active_set):
                method_votes = votes.get(idx, [])
                if not method_votes:
                    continue
                if mixed_mode == 'and':
                    should_prune = all(method_votes)
                else:
                    should_prune = any(method_votes)
                if should_prune and len(newly_asleep) < max_prune:
                    newly_asleep.append(idx)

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
                    if 'loss-based' in active_pruning_methods:
                        loss_scores[idx] = mean_score
                n_woken = len(woken)
                cumulative_flops += n_probed * (flops_per_sample / 3)

        tflops = cumulative_flops / 1e12

        newly_crossed = [t for t in remaining_thresholds if val_acc >= t]
        for t in newly_crossed:
            threshold_log[t] = {'epoch': epoch, 'tflops': tflops}
            remaining_thresholds.remove(t)

        results.append({
            'epoch':           epoch,
            'phase':           phase,
            'train_loss':      avg_loss,
            'val_acc':         val_acc,
            'cum_tflops':      tflops,
            'lr':              current_lr,
            'n_active':        len(active_set),
            'n_sleep':         len(sleep_set),
            'n_pruned':        n_pruned,
            'n_woken':         n_woken,
            'n_votes_forget':  n_votes_forget,
            'n_votes_loss':    n_votes_loss,
            'n_votes_softmax': n_votes_softmax,
            'elapsed_s':       time.time() - t0,
        })

        markers = ''.join(f' ✓{t}%' for t in newly_crossed)
        star    = '★' if val_acc == best_val_acc else ' '
        print(f'{epoch:>4}  {phase:>6}  {avg_loss:>8.4f}  {val_acc:>6.2f}%{star}'
              f'  {tflops:>10.4f}T  {len(active_set):>8,}  {len(sleep_set):>7,}'
              f'  {n_woken:>5}  {current_lr:>8.2e}{markers}')

        if epochs_no_improve >= early_stopping_patience:
            print(f'\n  Early stopping triggered after {early_stopping_patience} epochs without improvement.')
            break

    return results, threshold_log, best_model_state, warmup_end_epoch
