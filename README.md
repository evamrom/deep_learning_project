<div align="center">

# Replay-Augmented Dynamic Data Pruning<br/>for Image Classification

**Learn like a human: skip what's mastered, focus on what's hard.**

[![Paper](https://img.shields.io/badge/Paper-PDF-00802F?style=flat-square&logo=adobeacrobatreader&logoColor=white)](paper/replay_augmented_dynamic_data_pruning.pdf)
[![Poster](https://img.shields.io/badge/Poster-NeurIPS%202026%20·%20New%20in%20ML-7A4FC0?style=flat-square)](poster/poster.pdf)
[![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--18%20%2F%2050-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](notebooks/)
[![Colab](https://img.shields.io/badge/Run%20in-Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/evamrom/deep_learning_project/blob/main/notebooks/resnet18_cifar10_mixed_pruning.ipynb)

Lisa K. Rumplmayr · Huiting Tang · Arsen Yermukan · Eva Gubler<br/>
<sub>University of St. Gallen · Deep Learning, Spring 2026 · Prof. Damian Borth</sub>

</div>

---

Dynamic data pruning saves compute by dropping samples the model has already learned, but a dropped sample can quietly be forgotten. We treat the training set as a **sleep-and-reactivation system**: learned samples go to sleep, and a replay mechanism keeps checking on them and wakes up any the model starts getting wrong.

<div align="center">

| | CIFAR-10 | CIFAR-100 | EuroSAT | TinyImageNet |
|:--|:--:|:--:|:--:|:--:|
| Model | ResNet-18 | ResNet-18 | ResNet-18 | ResNet-50 |
| **Training compute saved** | **−60 %** | **−60 %** | **−78 %** | **−57 %** |
| Test accuracy vs. full data | −3.1 pp | −3.0 pp | −5.6 pp | −6.3 pp |

<sub>Mixed (OR) pruning with replay, compared with training on the full dataset.</sub>

</div>

If you can't give up any accuracy, Margin, Forget and EEPruning match the full-data baseline on CIFAR-10 while still cutting compute by 11–24 %.

## How it works

<table>
<tr>
<td width="52%" valign="top">

1. **Warm-up.** Train on the full dataset until validation accuracy passes a threshold.
2. **Prune.** After each epoch, a filter *F* moves samples the model has learned into the **sleep set**.
3. **Focus.** Training continues on the **active set** only, which shrinks to about 6 % of the data.
4. **Replay.** Each epoch, probe part of the sleep set. Misclassified samples go back into training. *Dynamic* replay adapts the probe rate to the validation trend.

</td>
<td width="48%" valign="top">

<img src="assets/active_set.png" alt="Validation accuracy and active-set size per epoch: after 9 warm-up epochs pruning starts and the active set falls to about 6 percent while accuracy reaches 90.8 percent" />
<sub>Mixed (OR) with replay on CIFAR-10. Accuracy keeps climbing while the active set collapses.</sub>

</td>
</tr>
</table>

**Six ways to decide that a sample is "learned":**

| Signal | Question it asks |
|:--|:--|
| Random | None. Samples are dropped at random, which is a surprisingly strong baseline. |
| Loss | Is the training loss already tiny? |
| Margin | Is the correct class far ahead of the runner-up? |
| Forget | Has the prediction stayed correct for several epochs? |
| EEPruning | Does an early-exit head already classify it confidently? |
| **Mixed** | Combines Forget, Loss and Margin, joined by **OR** (prune aggressively) or **AND** (prune cautiously). |

## Results

### CIFAR-10: compute saved per signal

<p align="center">
  <img src="assets/cifar10_savings.png" width="720" alt="Bar chart of compute saved on CIFAR-10: Mixed OR 60 percent, Random 30, Margin 24, Forget 21, Loss 16, EEPruning 11, Mixed AND 9" />
</p>
<p align="center"><sub>Best configuration per signal, ResNet-18. Accuracy gaps under 0.5 pp are within seed noise (σ ≈ 0.3–0.5 pp).</sub></p>

<table>
<tr>
<th width="50%">Replay adds accuracy</th>
<th width="50%">Every signal gets cheaper in our framework</th>
</tr>
<tr>
<td><img src="assets/replay.png" alt="Dumbbell chart: dynamic replay raises test accuracy by 1.3 pp for Mixed OR, 0.9 for Loss, 0.7 for Forget and 0.3 for Margin" /></td>
<td><img src="assets/recreations.png" alt="Dumbbell chart: our framework needs 73 percent less compute than the original protocol for Margin, 68 for Forget, 31 for EEPruning and 30 for Loss" /></td>
</tr>
<tr>
<td><sub>Dynamic replay recovers up to +1.3 pp at a moderate compute overhead.</sub></td>
<td><sub>Same signals as published, re-run on the same hardware: up to 73 % less compute.</sub></td>
</tr>
</table>

<details>
<summary><b>All runs per dataset</b> (scatter plots from the paper appendix)</summary>
<br/>

Each point is one run. Up and to the left is better (higher accuracy, less compute). The star marks the full-data baseline.

| CIFAR-10 · ResNet-18 | CIFAR-100 · ResNet-18 |
|:--:|:--:|
| <img src="paper/figures/experiment_comparison_cifar10.png" alt="All CIFAR-10 runs: test accuracy against total compute" /> | <img src="paper/figures/experiment_comparison_cifar100.png" alt="All CIFAR-100 runs: test accuracy against total compute" /> |
| **EuroSAT · ResNet-18** | **TinyImageNet · ResNet-50** |
| <img src="paper/figures/experiment_comparison_eurosat.png" alt="All EuroSAT runs: test accuracy against total compute" /> | <img src="paper/figures/experiment_comparison_Resnet50.png" alt="All TinyImageNet runs: test accuracy against total compute" /> |

</details>

## Run it

Each notebook is self-contained. It downloads its dataset, trains, and logs FLOPs and accuracy per epoch. We ran everything on Google Colab GPUs.

```bash
git clone https://github.com/evamrom/deep_learning_project.git
cd deep_learning_project
pip install -r requirements.txt
jupyter lab notebooks/
```

Choose the method in the notebook's `CONFIG` cell (`pruning_method`, `replay`, …). Each run writes a `config.json` with its metrics. `comparison_matrix.ipynb` collects all runs into the tables and plots above.

| Notebook | What it runs |
|:--|:--|
| [`resnet18_cifar10.ipynb`](notebooks/resnet18_cifar10.ipynb) | Baseline and the single signals (Random, Loss, Margin, Forget), each with or without replay |
| [`resnet18_cifar10_mixed_pruning.ipynb`](notebooks/resnet18_cifar10_mixed_pruning.ipynb) | Mixed pruning: Forget, Loss and Margin joined by OR / AND voting, with replay |
| [`resnet18_cifar10_eepruning.ipynb`](notebooks/resnet18_cifar10_eepruning.ipynb) | EEPruning (early-exit ResNet-18) with static or dynamic replay |
| [`eepruning_recreation_cifar10.ipynb`](notebooks/eepruning_recreation_cifar10.ipynb) | EEPruning under its original static protocol, used for the comparison above |
| [`resnet18_cifar100*.ipynb`](notebooks/) | The same pipelines on CIFAR-100 |
| [`resnet50_tiny_imagenet*.ipynb`](notebooks/) | ResNet-50 on TinyImageNet: baseline, EEPruning and Mixed pruning |
| [`comparison_matrix.ipynb`](notebooks/comparison_matrix.ipynb) | Aggregates all runs: best configurations and compute/accuracy scatter plots |
| [`seed_testing.ipynb`](notebooks/seed_testing.ipynb) | Seed robustness of the best Mixed and EEPruning settings |

## Repository layout

```
.
├── notebooks/      training pipelines and analysis (run from this folder)
├── experiments/    config + metrics JSON for every CIFAR-10 run
├── paper/          LaTeX source, figures and PDF of the paper
├── poster/         NeurIPS 2026 poster: LaTeX source, figure script, PDF
├── docs/           original project proposal
└── assets/         figures used in this README (made by poster/make_figures.py)
```

## Poster

<p align="center">
  <a href="poster/poster.pdf"><img src="assets/poster.jpg" width="460" alt="Poster: Replay-Augmented Dynamic Data Pruning for Image Classification, New in ML Workshop at NeurIPS 2026" /></a>
</p>
<p align="center"><sub>Presented at the New in ML Workshop @ NeurIPS 2026. Click for the PDF.</sub></p>

## Citation

```bibtex
@misc{rumplmayr2026replay,
  title        = {Replay-Augmented Dynamic Data Pruning for Image Classification},
  author       = {Rumplmayr, Lisa Katharina and Tang, Huiting and Yermukan, Arsen and Gubler, Eva},
  year         = {2026},
  howpublished = {New in ML Workshop @ NeurIPS 2026},
  url          = {https://github.com/evamrom/deep_learning_project}
}
```

## Acknowledgements

Built for the Deep Learning course (Spring 2026) of Prof. Damian Borth, Chair of AI & ML, University of St. Gallen. The pruning signals build on InfoBatch ([Qin et al., 2024](https://arxiv.org/abs/2303.04947)), forgetting events ([Toneva et al., 2019](https://arxiv.org/abs/1812.05159)), margin-based selection (Maroto & Frossard, 2024), dynamic data pruning ([Raju et al., 2021](https://arxiv.org/abs/2111.12621)) and EEPruning (Görmez & Koyuncu, 2026).
