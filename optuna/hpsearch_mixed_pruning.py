"""
Hyperparameter search for mixed-pruning ResNet-18/CIFAR-10.

Objective: maximize  best_val_acc / flops_ratio
           where     flops_ratio = actual_tflops / baseline_tflops
           i.e. reward high accuracy achieved with less training compute.

Run:
    python optuna/hpsearch_mixed_pruning.py
    python optuna/hpsearch_mixed_pruning.py --config config/hpsearch_mixed_pruning.toml

Results saved to: optuna/artifacts/mixed_pruning/
"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

import optuna
import torch
import torch.nn as nn
import torch.optim as optim
from optuna.samplers import TPESampler

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from mixed_pruning_core import (
    TRAIN_SIZE,
    build_cifar_resnet18,
    compute_flops_per_sample,
    setup_data,
    train,
)

ARTIFACTS_DIR = Path(__file__).parent / "artifacts" / "mixed_pruning"

METHOD_MAP = {
    "forget": "forget-based",
    "margin": "margin-based",
    "loss":   "loss-based",
}


def make_objective(cfg: dict, indexed_train_dataset, val_loader, train_loader,
                   flops_per_sample: float, device: torch.device):

    tr       = cfg["training"]
    data     = cfg["data"]
    search   = cfg["search"]
    ranges   = search["ranges"]
    n_epochs = search["search_epochs"]

    baseline_tflops = (n_epochs * TRAIN_SIZE * flops_per_sample) / 1e12

    def objective(trial: optuna.Trial) -> float:
        methods_str           = trial.suggest_categorical("active_methods",          ranges["active_methods"])
        mixed_mode            = trial.suggest_categorical("mixed_mode",            ranges["mixed_mode"])
        max_prune_fraction    = trial.suggest_float("max_prune_fraction",          *ranges["max_prune_fraction"])
        warmup_acc_threshold  = trial.suggest_float("warmup_acc_threshold",        *ranges["warmup_acc_threshold"])
        replay_probe_fraction = trial.suggest_float("replay_probe_fraction",       *ranges["replay_probe_fraction"])
        margin_threshold      = trial.suggest_float("margin_threshold",            *ranges["margin_threshold"])
        prune_ratio           = trial.suggest_float("prune_ratio",                 *ranges["prune_ratio"])

        active_methods = [METHOD_MAP[m] for m in methods_str.split("+")]

        print(
            f"\n[Trial {trial.number}]"
            f"  methods={methods_str}"
            f"  mode={mixed_mode}"
            f"  cap={max_prune_fraction:.2f}"
            f"  warmup_thr={warmup_acc_threshold:.1f}"
            f"  replay={replay_probe_fraction:.2f}"
            f"  margin={margin_threshold:.3f}"
            f"  prune_r={prune_ratio:.2f}"
        )

        model     = build_cifar_resnet18().to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=tr["lr"],
                              momentum=tr["momentum"], weight_decay=tr["weight_decay"])
        scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=tr["lr_schedule_milestones"], gamma=tr["lr_gamma"],
        )

        try:
            epoch_results, _, _, _ = train(
                model                    = model,
                train_loader             = train_loader,
                val_loader               = val_loader,
                criterion                = criterion,
                optimizer                = optimizer,
                scheduler                = scheduler,
                num_epochs               = n_epochs,
                flops_per_sample         = flops_per_sample,
                accuracy_thresholds      = [60, 70, 80, 90],
                device                   = device,
                early_stopping_patience  = 5,
                early_stopping_min_acc   = 90.0,
                warmup_mode              = 'accuracy',
                warmup_acc_threshold     = warmup_acc_threshold,
                mixed_mode               = mixed_mode,
                active_pruning_methods   = active_methods,
                max_prune_fraction       = max_prune_fraction,
                replay                   = True,
                replay_probe_fraction    = replay_probe_fraction,
                forget_patience_override = None,
                prune_ratio              = prune_ratio,
                use_rescaling            = True,
                margin_threshold         = margin_threshold,
                batch_size               = data["batch_size"],
                num_workers              = data["num_workers"],
                indexed_train_dataset    = indexed_train_dataset,
            )

            best_val_acc = max(r['val_acc'] for r in epoch_results)
            final_tflops = epoch_results[-1]['cum_tflops']
            flops_ratio  = final_tflops / max(baseline_tflops, 1e-9)
            score        = best_val_acc / flops_ratio

            print(f"  → best_val_acc={best_val_acc:.2f}%  flops_ratio={flops_ratio:.3f}  score={score:.2f}")
            return score

        except Exception:
            import traceback; traceback.print_exc()
            return 0.0

        finally:
            del model, optimizer, scheduler
            if device.type == "cuda":
                torch.cuda.empty_cache()
            elif device.type == "mps":
                torch.mps.empty_cache()

    return objective


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/mixed_pruning.toml",
                        help="Path to TOML config file")
    args = parser.parse_args()

    with open(ROOT / args.config, "rb") as f:
        cfg = tomllib.load(f)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    search = cfg["search"]
    tr     = cfg["training"]
    data   = cfg["data"]

    print(f"Config : {args.config}")
    print(f"Device : {device}")
    print(f"Trials : {search['n_trials']} × {search['search_epochs']} epochs")
    print(f"Output : {ARTIFACTS_DIR}\n")

    indexed_train_dataset, val_loader, train_loader = setup_data(
        str(ROOT / "data"), data["batch_size"], data["num_workers"], seed=search["seed"],
    )
    flops_per_sample = compute_flops_per_sample(device)
    baseline_tflops  = (search["search_epochs"] * TRAIN_SIZE * flops_per_sample) / 1e12
    print(f"FLOPs/sample : {flops_per_sample/1e9:.2f}G")
    print(f"Baseline TFLOPs (no pruning, {search['search_epochs']} epochs) : {baseline_tflops:.4f}T\n")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    sampler = TPESampler(seed=search["seed"])
    study   = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(
        make_objective(cfg, indexed_train_dataset, val_loader, train_loader,
                       flops_per_sample, device),
        n_trials=search["n_trials"],
        show_progress_bar=False,
    )

    study.trials_dataframe().to_csv(ARTIFACTS_DIR / "hpsearch.csv", index=False)

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    print(f"\n{len(completed)} completed out of {search['n_trials']} trials.")

    if not completed:
        print("All trials failed — check errors above.")
        return

    best = study.best_trial
    (ARTIFACTS_DIR / "best_params.json").write_text(json.dumps(
        {"score": best.value, "trial": best.number, "params": best.params}, indent=2,
    ))

    completed.sort(key=lambda t: t.value, reverse=True)
    print("\n=== TOP-3 TRIALS ===")
    for rank, t in enumerate(completed[:3], 1):
        print(f"Rank {rank}: Trial {t.number} | score={t.value:.2f}")
        for k, v in t.params.items():
            print(f"  {k}: {v:.4g}" if isinstance(v, float) else f"  {k}: {v}")

    print("\n=== BEST TRIAL ===")
    for k, v in best.params.items():
        print(f"  {k}: {v:.4g}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"  score (val_acc / flops_ratio): {best.value:.2f}")

    print(f"\n--- copy to {args.config.replace('hpsearch_', '')} ---")
    for k, v in best.params.items():
        print(f"  {k} = {v:.4g}" if isinstance(v, float) else f"  {k} = {v!r}")

    try:
        import optuna.visualization as vis
        for name, fig in {
            "optimization_history": vis.plot_optimization_history(study),
            "param_importances":    vis.plot_param_importances(study),
            "parallel_coordinate":  vis.plot_parallel_coordinate(study),
        }.items():
            path = ARTIFACTS_DIR / f"{name}.html"
            fig.write_html(str(path), include_plotlyjs=True)
            print(f"Saved: {path}")
    except Exception:
        pass


if __name__ == "__main__":
    main()
