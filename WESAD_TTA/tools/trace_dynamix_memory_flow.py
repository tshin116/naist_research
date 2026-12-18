#!/usr/bin/env python3
"""Trace DynaMix Memory Affine without modifying the adaptation implementation."""

import argparse
import os
from contextlib import redirect_stdout
from types import SimpleNamespace

import torch

from config import load_yaml
from TTA.adapt_algorithm.common import forward_with_features, logits_to_class_logits, set_dropout_eval
from TTA.adapt_algorithm.dynamix_memory_affine import (
    _apply_replay,
    _effective_gate,
    _prediction_metadata,
    _prepare_replay,
)
from TTA.setup import get_adaptation
from utils import get_device, get_model, get_target_dataset, set_seed


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def parse_args():
    parser = argparse.ArgumentParser(description="Trace every stage of predict-then-adapt DynaMix memory TTA.")
    parser.add_argument("--default_cfg", default="./cfg/default.yaml")
    parser.add_argument("--dataset_cfg", default="./cfg/dataset/wesad_3class.yaml")
    parser.add_argument("--algorithm_cfg", default="./cfg/algorithm/dynamix_memory_gamma_only_div.yaml")
    parser.add_argument("--resume", default="./ckpt_3class")
    parser.add_argument("--subject", default="S2")
    parser.add_argument("--num_batches", type=int, default=2)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max_memory_entries", type=int, default=8)
    parser.add_argument("--tensor_values", type=int, default=6)
    parser.add_argument("--output", default="./logs/dynamix_memory_flow_S2.txt")
    return parser.parse_args()


def build_args(cli):
    cfg = {}
    cfg.update(load_yaml(cli.default_cfg))
    cfg.update(load_yaml(cli.dataset_cfg))
    cfg.update(load_yaml(cli.algorithm_cfg))
    cfg["target_domain"] = cli.subject
    cfg["resume"] = cli.resume
    if cli.device is not None:
        cfg["device"] = cli.device
    return SimpleNamespace(**cfg)


def checkpoint_path(args):
    return os.path.join(
        args.resume,
        args.dataset,
        args.model,
        args.target_domain,
        f"{args.dataset}_{args.target_domain}_checkpoint.pt",
    )


def load_model(args, device):
    model = get_model(args).to(device)
    path = checkpoint_path(args)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model, path


def tensor_summary(value, count=6):
    tensor = value.detach().float().cpu().reshape(-1)
    head = ", ".join(f"{item:.6f}" for item in tensor[:count].tolist())
    return (
        f"shape={tuple(value.shape)} mean={tensor.mean():.6f} std={tensor.std(unbiased=False):.6f} "
        f"min={tensor.min():.6f} max={tensor.max():.6f} head=[{head}]"
    )


def counts_and_ratios(indices, num_classes):
    counts = torch.bincount(indices.detach().cpu().long(), minlength=num_classes)
    total = max(int(counts.sum()), 1)
    ratios = [float(value) / total for value in counts.tolist()]
    return counts.tolist(), ratios


def print_distribution(title, probs, pseudo, num_classes):
    counts, ratios = counts_and_ratios(pseudo, num_classes)
    mean_prob = probs.detach().mean(dim=0).cpu().tolist()
    print(f"{title}: counts={counts} ratios={[round(x, 4) for x in ratios]}")
    print(f"{title}: mean_probability={[round(x, 6) for x in mean_prob]}")


def named_bn_layers(wrapper):
    layer_ids = {id(layer) for layer in wrapper.bn_layers}
    return [(name, module) for name, module in wrapper.model.named_modules() if id(module) in layer_ids]


def print_bn_state(title, layers, tensor_values):
    print(f"\n[{title}] BN layers={len(layers)}")
    for name, layer in layers:
        print(f"  {name}: weights=(source={layer.source_weight:.6f}, ema={layer.ema_weight:.6f}, batch={layer.batch_weight:.6f})")
        print(f"    source_mean {tensor_summary(layer.source_mean, tensor_values)}")
        print(f"    source_var  {tensor_summary(layer.source_var, tensor_values)}")
        print(f"    ema_mean    {tensor_summary(layer.ema_mean, tensor_values)}")
        print(f"    ema_var     {tensor_summary(layer.ema_var, tensor_values)}")
        print(f"    batch_mean  {tensor_summary(layer.last_batch_mean, tensor_values)}")
        print(f"    batch_var   {tensor_summary(layer.last_batch_var, tensor_values)}")
        print(f"    gamma       {tensor_summary(layer.layer.weight, tensor_values)}")
        print(f"    beta        {tensor_summary(layer.layer.bias, tensor_values)}")


def print_memory(wrapper, max_entries):
    print(f"memory unique samples={len(wrapper.memory)} queue_sizes={wrapper.memory.sizes()}")
    for class_index, queue in enumerate(wrapper.memory.queues):
        print(f"  queue class={class_index} entries={len(queue)}")
        for index, entry in enumerate(list(queue)[:max_entries]):
            x = entry["x"].float().reshape(-1)
            print(
                "    "
                f"[{index}] seq={entry['sequence']} pseudo={entry['pseudo_label']} "
                f"argmax={entry['argmax_label']} p_class={entry['class_probability']:.6f} "
                f"confidence={entry['confidence']:.6f} entropy={entry['entropy']:.6f} "
                f"x_shape={tuple(entry['x'].shape)} x_mean={x.mean():.6f} x_std={x.std(unbiased=False):.6f}"
            )
        if len(queue) > max_entries:
            print(f"    ... {len(queue) - max_entries} more entries omitted")


@torch.no_grad()
def gate_probe(x, wrapper):
    probe_batch_weight = float(max(0.0, min(1.0, wrapper.probe_batch_weight)))
    wrapper.set_mixture_weights(1.0 - probe_batch_weight, 0.0, probe_batch_weight)
    outputs = wrapper.model(x)
    if isinstance(outputs, tuple):
        outputs = outputs[0]
    class_logits = logits_to_class_logits(outputs, wrapper.label_mode)
    probs = torch.softmax(class_logits, dim=1).clamp_min(wrapper.eps)
    pred_dist = probs.mean(dim=0)
    log_classes = torch.log(torch.tensor(float(probs.size(1)), device=probs.device))
    diversity = -(pred_dist * pred_dist.log()).sum()
    sample_entropy = -(probs * probs.log()).sum(dim=1).mean()
    gate_info = {
        "g_mi": float(((diversity - sample_entropy) / log_classes).clamp(0.0, 1.0).item()),
        "diversity_norm": float((diversity / log_classes).clamp(0.0, 1.0).item()),
        "sample_entropy_norm": float((sample_entropy / log_classes).clamp(0.0, 1.0).item()),
    }
    return gate_info, probs, class_logits.argmax(dim=1)


def trace(cli):
    args = build_args(cli)
    if args.online_update_mode != "predict_then_adapt":
        raise ValueError("This trace demonstrates predict_then_adapt; use a predict_then_adapt algorithm config.")

    set_seed(args.seed)
    device = get_device(args.device)
    target_loader = get_target_dataset(args)
    model, checkpoint = load_model(args, device)
    wrapper = get_adaptation(args, model)
    layers = named_bn_layers(wrapper)

    print("=" * 100)
    print("DynaMix Memory Affine execution trace")
    print(f"subject={args.target_domain} device={device} checkpoint={checkpoint}")
    print(f"dataset_cfg={cli.dataset_cfg}")
    print(f"algorithm_cfg={cli.algorithm_cfg}")
    print(f"online_update_mode={wrapper.online_update_mode} batch_size={args.batch_size}")
    print(f"memory_adapt_steps={wrapper.memory_adapt_steps} memory_tent_lr={wrapper.memory_tent_lr}")
    print(f"affine_update_mode={wrapper.affine_update_mode} memory_balanced={wrapper.memory_balanced}")
    print("Target labels are printed only after adaptation for diagnostics; they are never passed to TTA.")
    print("=" * 100)

    for batch_index, (x, y) in enumerate(target_loader):
        if batch_index >= cli.num_batches:
            break
        x = x.to(device)
        y = y.to(device)
        wrapper.model.train()
        if wrapper.disable_dropout:
            set_dropout_eval(wrapper.model)

        print(f"\n{'#' * 100}\nBATCH {batch_index}: x={tuple(x.shape)}")
        print(f"raw input summary: {tensor_summary(x, cli.tensor_values)}")
        print(f"state before batch: n_eff={wrapper.n_eff:.6f} affine={wrapper.affine_change()}")
        print_memory(wrapper, cli.max_memory_entries)

        print("\nSTEP 1: gate probe forward (no gradient, no EMA update, no memory update)")
        gate_info, gate_probs, gate_pseudo = gate_probe(x, wrapper)
        gate = _effective_gate(gate_info, wrapper)
        print(f"gate_info={gate_info} effective_gate={gate:.6f}")
        print_distribution("gate probe predictions", gate_probs, gate_pseudo, wrapper.num_classes)
        print_bn_state("after gate probe", layers, cli.tensor_values)

        print("\nSTEP 2: compute and install dynamic source/EMA/current weights")
        n_eff_before = wrapper.n_eff
        source_weight, ema_weight, batch_weight, rho = wrapper.compute_dynamic_weights(gate, x.size(0))
        wrapper.set_mixture_weights(source_weight, ema_weight, batch_weight)
        alpha = (1.0 - wrapper.ema_momentum) * gate if wrapper.gate_aware_ema else (1.0 - wrapper.ema_momentum)
        print(f"n_eff: {n_eff_before:.6f} -> {wrapper.n_eff:.6f}; rho={rho:.6f}")
        print(f"weights: source={source_weight:.6f} ema={ema_weight:.6f} batch={batch_weight:.6f}")
        print(f"EMA alpha={alpha:.6f} (ema_momentum={wrapper.ema_momentum:.6f})")

        print("\nSTEP 3: evaluated current-batch forward (this is the returned prediction)")
        eval_logits, _ = forward_with_features(wrapper.model, x)
        class_logits, eval_probs, confidence, pseudo, entropy = _prediction_metadata(
            eval_logits, wrapper.label_mode, wrapper.eps
        )
        print(f"model logits: {tensor_summary(eval_logits, cli.tensor_values)}")
        print_distribution("evaluated predictions", eval_probs, pseudo, wrapper.num_classes)
        print(f"confidence: {tensor_summary(confidence, cli.tensor_values)}")
        print(f"entropy:    {tensor_summary(entropy, cli.tensor_values)}")
        print_bn_state("after evaluated forward / before EMA update", layers, cli.tensor_values)

        print("\nSTEP 4: update target EMA exactly once from the evaluated current batch")
        ema_before = [(layer.ema_mean.clone(), layer.ema_var.clone()) for _, layer in layers]
        wrapper.update_ema_once(alpha)
        for (name, layer), (mean_before, var_before) in zip(layers, ema_before):
            print(
                f"  {name}: mean_delta_l2={(layer.ema_mean - mean_before).norm().item():.8f} "
                f"var_delta_l2={(layer.ema_var - var_before).norm().item():.8f}"
            )
            print(f"    ema_mean_after {tensor_summary(layer.ema_mean, cli.tensor_values)}")
            print(f"    ema_var_after  {tensor_summary(layer.ema_var, cli.tensor_values)}")

        print("\nSTEP 5: add evaluated current samples to formal class-wise memory")
        sizes_before = wrapper.memory.sizes()
        added = wrapper.memory.add_batch(
            x,
            eval_probs,
            entropy,
            wrapper.confidence_threshold,
            wrapper.memory_queue_mode,
            wrapper.soft_queue_threshold,
            wrapper.soft_queue_topk,
        )
        print(f"confidence_threshold={wrapper.confidence_threshold} added_entries={added}")
        print(f"queue sizes: {sizes_before} -> {wrapper.memory.sizes()}")
        print_memory(wrapper, cli.max_memory_entries)

        print("\nSTEP 6: construct replay batch from updated memory")
        replay_entries, skipped_reason = _prepare_replay(wrapper, x, eval_probs, entropy)
        replay_counts = [0] * wrapper.num_classes
        for entry in replay_entries:
            replay_counts[entry["pseudo_label"]] += 1
        print(f"skipped_reason={skipped_reason!r} replay_size={len(replay_entries)} counts={replay_counts}")
        for index, entry in enumerate(replay_entries):
            print(
                f"  replay[{index}] seq={entry['sequence']} pseudo={entry['pseudo_label']} "
                f"confidence={entry['confidence']:.6f} entropy={entry['entropy']:.6f}"
            )

        print("\nSTEP 7: replay forward/backward and gamma update")
        gamma_before = [layer.layer.weight.detach().clone() for _, layer in layers]
        beta_before = [layer.layer.bias.detach().clone() for _, layer in layers]
        result = _apply_replay(wrapper, x, replay_entries)
        replay_counts, losses, coverage, effective_lr, effective_steps, updated = result
        print(
            f"updated={updated} effective_lr={effective_lr:.8f} effective_steps={effective_steps} "
            f"coverage={coverage:.6f} replay_counts={replay_counts}"
        )
        print(f"mean losses over steps={losses}")
        for (name, layer), old_gamma, old_beta in zip(layers, gamma_before, beta_before):
            print(
                f"  {name}: gamma_step_delta_l2={(layer.layer.weight - old_gamma).norm().item():.8f} "
                f"beta_step_delta_l2={(layer.layer.bias - old_beta).norm().item():.8f}"
            )
        print(f"affine change from source after replay={wrapper.affine_change()}")
        print("EMA is not updated during replay. Its values remain those printed in STEP 4.")

        true_counts, true_ratios = counts_and_ratios(y, wrapper.num_classes)
        correct = int((pseudo.detach().cpu() == y.detach().cpu().long()).sum())
        print("\nSTEP 8: evaluation-only label diagnostics (not used above)")
        print(f"true counts={true_counts} ratios={[round(x, 4) for x in true_ratios]}")
        print(f"window accuracy for this batch={correct / max(len(y), 1):.6f}")
        print(f"forward count this batch = 2 + replay steps = {2 + effective_steps}")
        print("The replay update affects batch t+1; batch t is not forwarded again.")


def main():
    cli = parse_args()
    output_path = os.path.abspath(cli.output)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        import sys

        with redirect_stdout(Tee(sys.stdout, handle)):
            trace(cli)
            print(f"\nTrace saved to: {output_path}")


if __name__ == "__main__":
    main()
