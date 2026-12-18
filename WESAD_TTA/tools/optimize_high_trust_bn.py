#!/usr/bin/env python3
"""Tune High-Trust DynaMixBN on development subjects only.

The objective uses target labels of explicitly supplied validation subjects.
Never reuse those subjects as the final reported test set.
"""

import argparse
import os
from datetime import datetime
from types import SimpleNamespace

import optuna
import pandas as pd
import yaml

from compare_source_tent_oftta import evaluate_method
from config import load_yaml
from metrics import make_criterion, move_criterion_to_device
from utils import get_device, get_target_dataset, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Optuna tuning for memory-free High-Trust DynaMixBN.")
    parser.add_argument("--default_cfg", default="./cfg/default.yaml")
    parser.add_argument("--dataset_cfg", default="./cfg/dataset/wesad_3class.yaml")
    parser.add_argument("--resume", default="./ckpt_3class")
    parser.add_argument("--validation_subjects", nargs="+", required=True)
    parser.add_argument("--n_trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--study_name", default="DynaMixHighTrustBN")
    parser.add_argument("--output_dir", default=None)
    return parser.parse_args()


def base_config(cli):
    cfg = {}
    cfg.update(load_yaml(cli.default_cfg))
    cfg.update(load_yaml(cli.dataset_cfg))
    cfg.update(load_yaml("./cfg/algorithm/dynamix_high_trust_bn_diversity_gate.yaml"))
    cfg.update(
        {
            "resume": cli.resume,
            "seed": cli.seed,
            "memory_enabled": False,
            "memory_adapt_steps": 0,
            "affine_update_mode": "none",
            "high_trust_batch_base": 0.0,
        }
    )
    if cli.device is not None:
        cfg["device"] = cli.device
    return cfg


def sampled_config(trial, base):
    cfg = dict(base)
    gate_type = trial.suggest_categorical("gate_type", ["diversity", "mutual_information"])
    cfg.update(
        {
            "mi_gate": gate_type == "mutual_information",
            "high_trust_batch_base": 0.0,
            "high_trust_batch_ceiling": trial.suggest_float("batch_weight_ceiling", 0.3, 1.0),
            "high_trust_batch_power": trial.suggest_float("batch_weight_power", 1.0, 8.0),
            "rho_k": trial.suggest_float("rho_k", 32.0, 512.0, log=True),
            "ema_momentum": trial.suggest_float("ema_momentum", 0.5, 0.99),
        }
    )
    return cfg


def algorithm_config(best_params):
    return {
        "adaption": "dynamix_high_trust_memory_affine",
        "tent_steps": 1,
        "episodic": False,
        "disable_dropout": True,
        "dynamic_mixture_weights": True,
        "mi_gate": best_params["gate_type"] == "mutual_information",
        "mi_probe_batch_weight": 0.0,
        "mi_gate_power": 1.0,
        "mi_min_gate": 0.0,
        "rho_k": float(best_params["rho_k"]),
        "ema_momentum": float(best_params["ema_momentum"]),
        "gate_aware_ema": False,
        "high_trust_batch_base": 0.0,
        "high_trust_batch_ceiling": float(best_params["batch_weight_ceiling"]),
        "high_trust_batch_power": float(best_params["batch_weight_power"]),
        "memory_enabled": False,
        "memory_size_per_class": 64,
        "memory_samples_per_class": 8,
        "memory_batch_size": 24,
        "memory_min_samples": 8,
        "memory_balanced": True,
        "memory_sample_mode": "low_entropy",
        "confidence_threshold": 0.45,
        "memory_adapt_steps": 0,
        "memory_tent_lr": 0.001,
        "affine_update_mode": "none",
        "online_update_mode": "predict_then_adapt",
        "memory_queue_mode": "hard",
        "coverage_aware_update": False,
        "use_entropy_loss": False,
        "entropy_weight": 0.0,
        "use_memory_diversity_loss": False,
        "diversity_weight": 0.0,
        "use_topology_loss": False,
        "topology_weight": 0.0,
        "use_affine_reg": False,
        "affine_reg_weight": 0.0,
    }


def main():
    cli = parse_args()
    if len(set(cli.validation_subjects)) != len(cli.validation_subjects):
        raise ValueError("validation_subjects contains duplicates")

    output_dir = cli.output_dir or os.path.join(
        "./logs/wesad/optuna_high_trust_bn",
        f"{datetime.now().strftime('%y%m%d_%H%M%S')}_{cli.study_name}",
    )
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    storage = f"sqlite:///{os.path.join(output_dir, 'study.db')}"

    base = base_config(cli)
    device = get_device(base.get("device", "auto"))
    criterion_args = SimpleNamespace(**base)
    criterion = move_criterion_to_device(make_criterion(criterion_args), device)
    loaders = {}
    for subject in cli.validation_subjects:
        subject_cfg = dict(base, target_domain=subject)
        loaders[subject] = get_target_dataset(SimpleNamespace(**subject_cfg))

    def objective(trial):
        cfg = sampled_config(trial, base)
        scores = []
        for index, subject in enumerate(cli.validation_subjects):
            set_seed(cli.seed)
            args = SimpleNamespace(**dict(cfg, target_domain=subject))
            metrics = evaluate_method(args, loaders[subject], device, criterion)
            scores.append(metrics["mean_f1"])
            trial.report(sum(scores) / len(scores), step=index)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("subject_scores", dict(zip(cli.validation_subjects, scores)))
        return sum(scores) / len(scores)

    sampler = optuna.samplers.TPESampler(seed=cli.seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2)
    study = optuna.create_study(
        study_name=cli.study_name,
        storage=storage,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )
    study.optimize(objective, n_trials=cli.n_trials)

    trials = study.trials_dataframe()
    trials.to_csv(os.path.join(output_dir, "trials.csv"), index=False)
    best_algorithm = algorithm_config(study.best_params)
    best_cfg_path = os.path.join(output_dir, "dynamix_high_trust_bn_optuna_best.yaml")
    with open(best_cfg_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(best_algorithm, handle, sort_keys=False)

    summary = [
        "# Optuna High-Trust BN Tuning",
        "",
        f"- Validation subjects only: `{', '.join(cli.validation_subjects)}`",
        f"- Trials requested: `{cli.n_trials}`",
        f"- Best validation Macro-F1: `{study.best_value:.6f}`",
        "- Final test subjects must be disjoint from the validation subjects.",
        "",
        "## Best Parameters",
        "",
        "```yaml",
        yaml.safe_dump(study.best_params, sort_keys=False).strip(),
        "```",
        "",
        f"Best config: `{best_cfg_path}`",
    ]
    with open(os.path.join(output_dir, "summary.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(summary) + "\n")

    print(f"Best validation Macro-F1: {study.best_value:.6f}")
    print(f"Best parameters: {study.best_params}")
    print(f"Output directory: {output_dir}")
    print(f"Best algorithm config: {best_cfg_path}")


if __name__ == "__main__":
    main()
