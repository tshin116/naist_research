"""Test-Time Adaptation 手法を選択してモデルを組み立てる。"""

import torch

from TTA.adapt_algorithm import delta, dua, dynamix_ema_oftta as dynamix_ema_oftta_shared, dynamix_ema_oftta_layerwise as dynamix_ema_oftta, dynamix_feature_diverse_memory_affine, dynamix_high_trust_memory_affine, dynamix_high_trust_transition_aware, dynamix_high_trust_transition_confidence_aware, dynamix_memory_affine, ema_tent, mem_oftta, mi_dynamic_ema_tent, minimal_balanced_memory_affine_probe, norm, note, oftta, online_fixed_weight_bn_mixing, online_percentile_dynamix_bn, online_percentile_dynamix_bn_smoothed, physioreg_dynamix_bn, pl, realistic_tta, rotta, sar, self_calibrating_high_trust_bn, shot, t3a, tast, tast_bn, tema, tent


def setup_source(args, model):
    """適応なしの source モデルとして評価モードにする。"""
    model.eval()
    return model


def setup_tent(args, model):
    """Tent 用に BatchNorm1d だけを更新可能にしてラップする。"""
    model = tent.configure_model(model, disable_dropout=getattr(args, "disable_dropout", False))
    params, _ = tent.collect_params(model)
    optimizer = torch.optim.Adam(params, lr=args.tent_lr, betas=(0.9, 0.999), weight_decay=0.0)
    return tent.Tent(
        model,
        optimizer,
        steps=args.tent_steps,
        episodic=args.episodic,
        label_mode=getattr(args, "label_mode", "binary"),
        disable_dropout=getattr(args, "disable_dropout", False),
    )


def setup_ema_tent(args, model):
    """EMA-Tent 用に BatchNorm1d 統計を source/EMA/current batch の混合にする。"""
    model = ema_tent.configure_model(model, args)
    params, _ = ema_tent.collect_params(model)
    optimizer = torch.optim.Adam(params, lr=args.tent_lr, betas=(0.9, 0.999), weight_decay=0.0)
    return ema_tent.EMATent(
        model,
        optimizer,
        steps=args.tent_steps,
        episodic=args.episodic,
        label_mode=getattr(args, "label_mode", "binary"),
        args=args,
    )


def setup_mi_dynamic_ema_tent(args, model):
    """MI-gated Dynamic EMA-Tent 用に BN1d 統計混合を設定する。"""
    model = mi_dynamic_ema_tent.configure_model(model, args)
    params, _ = mi_dynamic_ema_tent.collect_params(model)
    optimizer = torch.optim.Adam(params, lr=args.tent_lr, betas=(0.9, 0.999), weight_decay=0.0)
    return mi_dynamic_ema_tent.MIDynamicEMATent(
        model,
        optimizer,
        steps=args.tent_steps,
        episodic=args.episodic,
        label_mode=getattr(args, "label_mode", "binary"),
        args=args,
    )


def setup_dynamix_memory_affine(args, model):
    """Configure strict-online DynaMixBN memory replay for BN affine only."""
    model = dynamix_memory_affine.configure_model(model, args)
    params, _ = dynamix_memory_affine.collect_params(model)
    optimizer = None
    if params:
        optimizer = torch.optim.Adam(
            params,
            lr=args.memory_tent_lr,
            betas=(0.9, 0.999),
            weight_decay=0.0,
        )
    return dynamix_memory_affine.DynaMixMemoryAffine(
        model,
        optimizer=optimizer,
        steps=args.tent_steps,
        episodic=args.episodic,
        label_mode=getattr(args, "label_mode", "binary"),
        args=args,
    )


def setup_dynamix_high_trust_memory_affine(args, model):
    """Configure the separate high-trust-current DynaMixBN memory variant."""
    model = dynamix_high_trust_memory_affine.configure_model(model, args)
    params, _ = dynamix_high_trust_memory_affine.collect_params(model)
    optimizer = None
    if params:
        optimizer = torch.optim.Adam(
            params,
            lr=args.memory_tent_lr,
            betas=(0.9, 0.999),
            weight_decay=0.0,
        )
    return dynamix_high_trust_memory_affine.DynaMixHighTrustMemoryAffine(
        model,
        optimizer=optimizer,
        steps=args.tent_steps,
        episodic=args.episodic,
        label_mode=getattr(args, "label_mode", "binary"),
        args=args,
    )


def setup_dynamix_high_trust_transition_aware(args, model):
    """Configure high-trust DynaMixBN with parameter-free transition gating."""
    model = dynamix_high_trust_transition_aware.configure_model(model, args)
    params, _ = dynamix_high_trust_transition_aware.collect_params(model)
    optimizer = None
    if params:
        optimizer = torch.optim.Adam(
            params,
            lr=args.memory_tent_lr,
            betas=(0.9, 0.999),
            weight_decay=0.0,
        )
    return dynamix_high_trust_transition_aware.DynaMixHighTrustTransitionAware(
        model,
        optimizer=optimizer,
        steps=args.tent_steps,
        episodic=args.episodic,
        label_mode=getattr(args, "label_mode", "binary"),
        args=args,
    )


def setup_dynamix_high_trust_transition_confidence_aware(args, model):
    """Configure transition- and confidence-aware HighTrust DynaMixBN."""
    model = dynamix_high_trust_transition_confidence_aware.configure_model(model, args)
    params, _ = dynamix_high_trust_transition_confidence_aware.collect_params(model)
    optimizer = None
    if params:
        optimizer = torch.optim.Adam(
            params,
            lr=args.memory_tent_lr,
            betas=(0.9, 0.999),
            weight_decay=0.0,
        )
    return dynamix_high_trust_transition_confidence_aware.DynaMixHighTrustTransitionConfidenceAware(
        model,
        optimizer=optimizer,
        steps=args.tent_steps,
        episodic=args.episodic,
        label_mode=getattr(args, "label_mode", "binary"),
        args=args,
    )


def setup_self_calibrating_high_trust_bn(args, model):
    """Configure label-free online self-calibration of Optuna HighTrust BN."""
    model = self_calibrating_high_trust_bn.configure_model(model, args)
    params, _ = self_calibrating_high_trust_bn.collect_params(model)
    optimizer = None
    if params:
        optimizer = torch.optim.Adam(
            params,
            lr=args.memory_tent_lr,
            betas=(0.9, 0.999),
            weight_decay=0.0,
        )
    return self_calibrating_high_trust_bn.SelfCalibratingHighTrustBN(
        model,
        optimizer=optimizer,
        steps=args.tent_steps,
        episodic=args.episodic,
        label_mode=getattr(args, "label_mode", "binary"),
        args=args,
    )


def setup_online_percentile_dynamix_bn(args, model):
    """Configure strict online label-free percentile DynaMixBN."""
    model = online_percentile_dynamix_bn.configure_model(model, args)
    params, _ = online_percentile_dynamix_bn.collect_params(model)
    optimizer = None
    if params:
        optimizer = torch.optim.Adam(
            params,
            lr=args.memory_tent_lr,
            betas=(0.9, 0.999),
            weight_decay=0.0,
        )
    return online_percentile_dynamix_bn.OnlinePercentileDynaMixBN(
        model,
        optimizer=optimizer,
        steps=args.tent_steps,
        episodic=args.episodic,
        label_mode=getattr(args, "label_mode", "binary"),
        args=args,
    )


def setup_online_percentile_dynamix_bn_smoothed(args, model):
    """Configure smoothed strict online label-free percentile DynaMixBN."""
    model = online_percentile_dynamix_bn_smoothed.configure_model(model, args)
    params, _ = online_percentile_dynamix_bn_smoothed.collect_params(model)
    optimizer = None
    if params:
        optimizer = torch.optim.Adam(
            params,
            lr=args.memory_tent_lr,
            betas=(0.9, 0.999),
            weight_decay=0.0,
        )
    return online_percentile_dynamix_bn_smoothed.OnlinePercentileDynaMixBNSmoothed(
        model,
        optimizer=optimizer,
        steps=args.tent_steps,
        episodic=args.episodic,
        label_mode=getattr(args, "label_mode", "binary"),
        args=args,
    )


def setup_online_fixed_weight_bn_mixing(args, model):
    """Configure fixed-current-weight BN mixing for gate ablation."""
    model = online_fixed_weight_bn_mixing.configure_model(model, args)
    params, _ = online_fixed_weight_bn_mixing.collect_params(model)
    optimizer = None
    if params:
        optimizer = torch.optim.Adam(
            params,
            lr=args.memory_tent_lr,
            betas=(0.9, 0.999),
            weight_decay=0.0,
        )
    return online_fixed_weight_bn_mixing.OnlineFixedWeightBNMixing(
        model,
        optimizer=optimizer,
        steps=args.tent_steps,
        episodic=args.episodic,
        label_mode=getattr(args, "label_mode", "binary"),
        args=args,
    )


def setup_minimal_affine_probe(args, model):
    """Configure matched current-vs-balanced-memory BN affine probes."""
    model = minimal_balanced_memory_affine_probe.configure_model(model, args)
    params, _ = minimal_balanced_memory_affine_probe.collect_params(model)
    optimizer = torch.optim.Adam(
        params,
        lr=args.tent_lr,
        betas=(0.9, 0.999),
        weight_decay=0.0,
    )
    probe_cls = (
        minimal_balanced_memory_affine_probe.MinimalBalancedMemoryAffineProbe
        if args.adaption == "minimal_balanced_memory_affine_probe"
        else minimal_balanced_memory_affine_probe.MinimalCurrentAffineProbe
    )
    return probe_cls(
        model,
        optimizer=optimizer,
        steps=args.tent_steps,
        episodic=args.episodic,
        label_mode=getattr(args, "label_mode", "binary"),
        args=args,
    )


def setup_dynamix_feature_diverse_memory_affine(args, model):
    """Configure source-free feature-diverse online replay for BN gamma."""
    model = dynamix_feature_diverse_memory_affine.configure_model(model, args)
    params, _ = dynamix_feature_diverse_memory_affine.collect_params(model)
    optimizer = None
    if params:
        optimizer = torch.optim.Adam(
            params,
            lr=args.memory_tent_lr,
            betas=(0.9, 0.999),
            weight_decay=0.0,
        )
    return dynamix_feature_diverse_memory_affine.DynaMixFeatureDiverseMemoryAffine(
        model,
        optimizer=optimizer,
        steps=args.tent_steps,
        episodic=args.episodic,
        label_mode=getattr(args, "label_mode", "binary"),
        args=args,
    )


def setup_physioreg_dynamix_bn(args, model):
    """Configure temporal-stability-gated DynaMixBN."""
    model = physioreg_dynamix_bn.configure_model(model, args)
    params, _ = physioreg_dynamix_bn.collect_params(model)
    optimizer = None
    if params:
        optimizer = torch.optim.Adam(
            params,
            lr=args.tent_lr,
            betas=(0.9, 0.999),
            weight_decay=0.0,
        )
    return physioreg_dynamix_bn.PhysioRegDynaMixBN(
        model,
        optimizer=optimizer,
        steps=args.tent_steps,
        episodic=args.episodic,
        label_mode=getattr(args, "label_mode", "binary"),
        args=args,
    )


def setup_norm(args, model):
    return norm.NORM(args, model)


def setup_realistic_tta(args, model):
    return realistic_tta.RealisticTTA(args, model)


def setup_tema(args, model):
    return tema.TEMA(args, model)


def setup_dua(args, model):
    return dua.DUA(args, model)


def setup_note(args, model):
    return note.NOTE(args, model)


def setup_rotta(args, model):
    return rotta.RoTTA(args, model)


def setup_delta(args, model):
    return delta.DELTA(args, model)


def setup_pl(args, model):
    model = pl.configure_model(model)
    params, _ = pl.collect_params(model)
    optimizer = torch.optim.Adam(params, lr=args.tta_lr, betas=(0.9, 0.999), weight_decay=0.0)
    return pl.PL(model=model, args=args, optimizer=optimizer, steps=args.tta_steps, episodic=args.episodic)


def setup_shot(args, model):
    model = shot.configure_model(model)
    params, _ = shot.collect_params(model)
    optimizer = torch.optim.Adam(params, lr=args.tta_lr, betas=(0.9, 0.999), weight_decay=0.0)
    return shot.SHOT(model=model, args=args, optimizer=optimizer, steps=args.tta_steps, episodic=args.episodic)


def setup_sar(args, model):
    model = sar.configure_model(model)
    params, _ = sar.collect_params(model)
    optimizer = sar.SAM(params, torch.optim.SGD, lr=args.tta_lr, momentum=0.9)
    return sar.SAR(model=model, args=args, optimizer=optimizer, steps=args.tta_steps, episodic=args.episodic)


def setup_t3a(args, model):
    model = t3a.configure_model(model)
    return t3a.t3a(args=args, model=model, optimizer=None, steps=args.tta_steps, episodic=args.episodic)


def setup_oftta(args, model):
    model = oftta.configure_model(model)
    return oftta.OFTTA(args=args, model=model, optimizer=None, steps=args.tta_steps, episodic=args.episodic)


def setup_dynamix_ema_oftta(args, model):
    model = dynamix_ema_oftta.configure_model(model, args)
    params, _ = dynamix_ema_oftta.collect_params(model)
    optimizer = torch.optim.Adam(params, lr=args.tent_lr, betas=(0.9, 0.999), weight_decay=0.0) if params else None
    return dynamix_ema_oftta.DynaMixEMAOFTTA(
        model,
        optimizer=optimizer,
        steps=args.tta_steps,
        episodic=args.episodic,
        label_mode=getattr(args, "label_mode", "binary"),
        args=args,
    )


def setup_dynamix_ema_oftta_shared(args, model):
    model = dynamix_ema_oftta_shared.configure_model(model, args)
    params, _ = dynamix_ema_oftta_shared.collect_params(model)
    optimizer = torch.optim.Adam(params, lr=args.tent_lr, betas=(0.9, 0.999), weight_decay=0.0) if params else None
    return dynamix_ema_oftta_shared.DynaMixEMAOFTTA(
        model,
        optimizer=optimizer,
        steps=args.tta_steps,
        episodic=args.episodic,
        label_mode=getattr(args, "label_mode", "binary"),
        args=args,
    )


def setup_mem_oftta(args, model):
    model = mem_oftta.configure_model(model)
    return mem_oftta.MemOFTTA(args=args, model=model, optimizer=None, steps=args.tta_steps, episodic=args.episodic)


def setup_tast(args, model):
    model = tast.configure_model(model)
    return tast.TAST(args=args, model=model, optimizer=None, steps=args.tta_steps, episodic=args.episodic)


def setup_tast_bn(args, model):
    model = tast_bn.configure_model(model)
    params, _ = tast_bn.collect_params(model)
    optimizer = torch.optim.Adam(params, lr=args.tta_lr, betas=(0.9, 0.999), weight_decay=0.0)
    return tast_bn.TAST_BN(args=args, model=model, optimizer=optimizer, steps=args.tta_steps, episodic=args.episodic)


def get_adaptation(args, base_model):
    """`args.adaption` に応じて TTA モデルを返す。"""
    if args.adaption == "source":
        return setup_source(args, base_model)
    if args.adaption == "tent":
        return setup_tent(args, base_model)
    if args.adaption == "ema_tent":
        return setup_ema_tent(args, base_model)
    if args.adaption == "mi_dynamic_ema_tent":
        return setup_mi_dynamic_ema_tent(args, base_model)
    if args.adaption == "dynamix_memory_affine":
        return setup_dynamix_memory_affine(args, base_model)
    if args.adaption == "dynamix_high_trust_memory_affine":
        return setup_dynamix_high_trust_memory_affine(args, base_model)
    if args.adaption == "dynamix_high_trust_transition_aware":
        return setup_dynamix_high_trust_transition_aware(args, base_model)
    if args.adaption == "dynamix_high_trust_transition_confidence_aware":
        return setup_dynamix_high_trust_transition_confidence_aware(args, base_model)
    if args.adaption == "self_calibrating_high_trust_bn":
        return setup_self_calibrating_high_trust_bn(args, base_model)
    if args.adaption == "online_percentile_dynamix_bn":
        return setup_online_percentile_dynamix_bn(args, base_model)
    if args.adaption == "online_percentile_dynamix_bn_smoothed":
        return setup_online_percentile_dynamix_bn_smoothed(args, base_model)
    if args.adaption == "online_fixed_weight_bn_mixing":
        return setup_online_fixed_weight_bn_mixing(args, base_model)
    if args.adaption in {"minimal_current_affine_probe", "minimal_balanced_memory_affine_probe"}:
        return setup_minimal_affine_probe(args, base_model)
    if args.adaption == "dynamix_feature_diverse_memory_affine":
        return setup_dynamix_feature_diverse_memory_affine(args, base_model)
    if args.adaption in {"physioreg_dynamix_bn", "physioreg_dynamix_bn_safe_entropy"}:
        return setup_physioreg_dynamix_bn(args, base_model)
    if args.adaption == "norm":
        return setup_norm(args, base_model)
    if args.adaption == "realistic_tta":
        return setup_realistic_tta(args, base_model)
    if args.adaption == "tema":
        return setup_tema(args, base_model)
    if args.adaption == "dua":
        return setup_dua(args, base_model)
    if args.adaption == "note":
        return setup_note(args, base_model)
    if args.adaption == "rotta":
        return setup_rotta(args, base_model)
    if args.adaption == "delta":
        return setup_delta(args, base_model)
    if args.adaption == "pl":
        return setup_pl(args, base_model)
    if args.adaption == "shot":
        return setup_shot(args, base_model)
    if args.adaption == "sar":
        return setup_sar(args, base_model)
    if args.adaption == "t3a":
        return setup_t3a(args, base_model)
    if args.adaption == "oftta":
        return setup_oftta(args, base_model)
    if args.adaption == "dynamix_ema_oftta":
        return setup_dynamix_ema_oftta(args, base_model)
    if args.adaption == "dynamix_ema_oftta_shared":
        return setup_dynamix_ema_oftta_shared(args, base_model)
    if args.adaption == "mem_oftta":
        return setup_mem_oftta(args, base_model)
    if args.adaption == "tast":
        return setup_tast(args, base_model)
    if args.adaption == "tast_bn":
        return setup_tast_bn(args, base_model)
    raise ValueError(f"Unknown adaptation: {args.adaption}")
