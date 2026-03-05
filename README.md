# Replay-Augmented Dynamic Data Pruning for Image Classification

**Team:** Lisa Katharina Rumplmayr, Huiting Tang, Arsen Yarmukan, Eva Amromin — Deep Deep Learning
**Course:** Deep Learning, Spring 2026 — University of St. Gallen

## Research Question

Can image classification training be reformulated as a dynamic sleep-and-reactivation system in which samples are temporarily removed once mastered and selectively replayed when needed, thereby reducing compute-to-accuracy without sacrificing final model performance?

## Project Structure

```
notebooks/       # Jupyter notebooks
documents/       # Proposal and other docs
```

## Experiment Flow

### 1. Baseline
Train ResNet-18 on the full CIFAR-10 dataset (no pruning) to establish a baseline for compute-to-accuracy (measured in FLOPs).

### 2. Implement Sleep/Replay Framework
Model the dataset as a stateful system:
- **Active Set** — samples used for training each epoch
- **Sleep Set** — samples temporarily removed (confidently learned)

**Warm-up Phase:** Train on the full dataset; determine warm-up length dynamically via elbow/knee detection in validation loss.

**Dynamic Pruning Phase:** After each epoch, apply a pruning signal. When a sample appears "learned" (low loss, high margin, stable prediction), move it to the sleep set.

**Replay Mechanism:** Each epoch, probe a small percentage of the sleep set. If a sample is misclassified, move it back to the active set. This prevents catastrophic forgetting.

### 3. Compare Filtering Methods
Adapt and compare different pruning signals:
1. Random removal
2. Loss-based pruning
3. Margin-based pruning
4. Forgetting-based pruning
5. Early Exit Gate

### 4. Tune Replay Percentage
Experiment with different replay rates: 1%, 5%, 10%.

### 5. Measure Results
Primary metric: **FLOPs required to reach a given accuracy** (60%, 70%, 80%, 90%).
Additional metrics: validation accuracy, test accuracy, training time, active set size over epochs.

### 6. (Optional) Generalize
Try the framework on a different dataset (e.g., Fashion-MNIST).

## Key References

- Qin et al. (2024). *InfoBatch: Loss-based Data Pruning for Efficient Deep Learning Training.*
- Görmez & Koyuncu (2026). *EEPrune: Early Exit Gate for Efficient Training.*
- Raju et al. (2021). *Accelerating Deep Learning with Dynamic Data Pruning.*
- Toneva et al. (2018). *An Empirical Study of Example Forgetting during Deep Neural Network Learning.*
- Maroto & Frossard (2024). *Margin-Based Data Selection for Efficient Learning.*
