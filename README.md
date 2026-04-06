# Replay-Augmented Dynamic Data Pruning for Image Classification

**Team:** Lisa Katharina Rumplmayr, Huiting Tang, Arsen Yarmukan, Eva Amromin

## Research Question

Can image classification training be reformulated as a dynamic sleep-and-reactivation system in which samples are temporarily removed once mastered and selectively replayed when needed, thereby reducing compute-to-accuracy without sacrificing final model performance?

## Project Structure

```
config/
  baseline.toml                    # Baseline experiment config
  mixed_pruning.toml               # Mixed pruning experiment + HP search config

notebooks/
  resnet18_cifar10.ipynb           # Baseline (no pruning) — compute-to-accuracy reference
  resnet18_cifar10_mixed_pruning.ipynb  # Mixed pruning experiment (forget + loss + margin)
  hpsearch_mixed_pruning_colab.ipynb   # Self-contained HP search notebook for Colab/VS Code
  comparison_matrix.ipynb          # Results comparison across methods

src/
  baseline_core.py                 # Shared training code for baseline (model, data, train loop)
  mixed_pruning_core.py            # Shared training code for mixed pruning

optuna/
  hpsearch_mixed_pruning.py        # HP search script (reads from config/)
  artifacts/mixed_pruning/         # Search results: hpsearch.csv, best_params.json, plots

documents/
  Deep_Deep_Learning_Proposal.pdf
```

## Experiment Flow

### 1. Baseline
`notebooks/resnet18_cifar10.ipynb`

Train ResNet-18 on the full CIFAR-10 dataset (no pruning) to establish a reference **compute-to-accuracy curve** — FLOPs required to reach 60%, 70%, 80%, 90% validation accuracy. All pruning experiments are compared against this.

### 2. Sleep/Replay Framework

Each experiment follows the same two-phase structure:

**Warmup phase:** Train on the full active set until a trigger condition is met (e.g. val accuracy ≥ threshold). No pruning during this phase.

**Main phase:** After each epoch, pruning signals vote on which samples to move to the **sleep set**. A cap (`max_prune_fraction`) limits how many samples can be pruned per epoch. A replay mechanism probes a fraction of the sleep set each epoch and wakes any misclassified samples back into the active set.

### 3. Mixed Pruning
`notebooks/resnet18_cifar10_mixed_pruning.ipynb`

Combines three pruning signals with AND/OR voting logic:

| Method | Signal | Prunes when... |
|---|---|---|
| Forget-based | Consecutive correct predictions | Sample correct ≥ `forget_patience` epochs in a row |
| Loss-based | Per-sample training loss | Loss below mean for `prune_ratio` fraction of samples |
| Margin-based | Softmax confidence | Correct-class probability > `margin_threshold` |

- **AND mode** — sample pruned only if all active methods agree (conservative)
- **OR mode** — sample pruned if any method votes to prune (aggressive)

### 4. Hyperparameter Search
`optuna/hpsearch_mixed_pruning.py` · `notebooks/hpsearch_mixed_pruning_colab.ipynb`

Optuna TPE search over pruning hyperparameters. Searches over all 7 method combinations (singles, pairs, all three) and both AND/OR modes.

**Objective:** `best_val_acc / flops_ratio` — rewards high accuracy achieved with less training compute than the no-pruning baseline.

**Searched parameters** (ranges in `config/mixed_pruning.toml`):

| Parameter | Range |
|---|---|
| `active_methods` | all subsets of {forget, margin, loss} |
| `mixed_mode` | `and`, `or` |
| `max_prune_fraction` | 0.05 – 0.40 |
| `warmup_acc_threshold` | 65% – 88% |
| `replay_probe_fraction` | 0.05 – 0.25 |
| `margin_threshold` | 0.80 – 0.99 |
| `prune_ratio` | 0.05 – 0.50 |

**Run locally:**
```bash
python optuna/hpsearch_mixed_pruning.py --config config/mixed_pruning.toml
```

**Run on Colab GPU:** open `notebooks/hpsearch_mixed_pruning_colab.ipynb` in VS Code, connect to a Colab runtime, run all cells.

### 5. Metrics

Primary: **FLOPs to reach a given accuracy** (60%, 70%, 80%, 90%)  
Secondary: final val accuracy, active set size over epochs, pruned/woken counts per epoch

## Key References

- Qin et al. (2024). *InfoBatch: Loss-based Data Pruning for Efficient Deep Learning Training.*
- Görmez & Koyuncu (2026). *EEPrune: Early Exit Gate for Efficient Training.*
- Raju et al. (2021). *Accelerating Deep Learning with Dynamic Data Pruning.*
- Toneva et al. (2018). *An Empirical Study of Example Forgetting during Deep Neural Network Learning.*
- Maroto & Frossard (2024). *Margin-Based Data Selection for Efficient Learning.*
