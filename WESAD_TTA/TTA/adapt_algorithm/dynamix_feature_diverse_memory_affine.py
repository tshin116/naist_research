"""Source-free feature-diverse online memory for DynaMixBN gamma adaptation."""

from collections import deque
import math

import torch
import torch.nn.functional as F

from TTA.adapt_algorithm import dynamix_high_trust_memory_affine
from TTA.adapt_algorithm.dynamix_memory_affine import ClasswiseOnlineMemory


FEATURE_MEMORY_SCOPES = {"global", "classwise"}


def _normalized_feature(feature):
    if feature is None:
        raise ValueError("Feature-diverse memory requires model features")
    return F.normalize(feature.detach().flatten(1).float(), dim=1).cpu()


def _entry_quality(entry, temperature):
    confidence = max(float(entry["confidence"]), 1e-8)
    entropy_factor = math.exp(-float(entry["entropy"]) / max(float(temperature), 1e-8))
    return confidence * entropy_factor


def kcenter_select(entries, count, quality_weight=0.0, temperature=1.0):
    """Deterministic cosine k-center selection with optional reliability weighting."""
    entries = list(entries)
    count = min(max(int(count), 0), len(entries))
    if count == 0:
        return []
    features = torch.stack([entry["feature"] for entry in entries])
    features = F.normalize(features.float(), dim=1)
    quality = torch.tensor([_entry_quality(entry, temperature) for entry in entries])
    first = int(quality.argmax().item())
    selected = [first]
    available = torch.ones(len(entries), dtype=torch.bool)
    available[first] = False
    min_distance = 1.0 - features @ features[first]
    while len(selected) < count:
        scores = min_distance.clamp_min(0.0)
        if quality_weight > 0.0:
            scores = scores * quality.clamp_min(1e-8).pow(float(quality_weight))
        scores = scores.masked_fill(~available, -1.0)
        next_index = int(scores.argmax().item())
        selected.append(next_index)
        available[next_index] = False
        distance = 1.0 - features @ features[next_index]
        min_distance = torch.minimum(min_distance, distance)
    return [entries[index] for index in selected]


def feature_distance_stats(entries):
    if len(entries) < 2:
        return 0.0, 0.0
    features = F.normalize(torch.stack([entry["feature"] for entry in entries]).float(), dim=1)
    distance = 1.0 - features @ features.T
    upper = distance[torch.triu(torch.ones_like(distance, dtype=torch.bool), diagonal=1)]
    return float(upper.mean().item()), float(upper.min().item())


class FeatureDiverseOnlineMemory(ClasswiseOnlineMemory):
    """Bounded online memory retained and replayed by feature-space coverage."""

    def __init__(self, num_classes, size_per_class, scope, quality_weight, temperature):
        super().__init__(num_classes, size_per_class)
        if scope not in FEATURE_MEMORY_SCOPES:
            raise ValueError(f"Unknown feature_memory_scope: {scope}")
        self.scope = scope
        self.quality_weight = float(quality_weight)
        self.temperature = float(temperature)
        self.queues = [deque() for _ in range(self.num_classes)]
        self.last_candidate_count = 0
        self.last_replay_pairwise_distance = 0.0
        self.last_replay_min_distance = 0.0

    def clear(self):
        super().clear()
        self.last_candidate_count = 0
        self.last_replay_pairwise_distance = 0.0
        self.last_replay_min_distance = 0.0

    def _all_entries(self):
        return [entry for queue in self.queues for entry in queue]

    def _replace(self, entries):
        self.queues = [deque() for _ in range(self.num_classes)]
        for entry in entries:
            self.queues[entry["pseudo_label"]].append(entry)

    def _prune(self):
        if self.scope == "global":
            capacity = self.num_classes * self.size_per_class
            self._replace(kcenter_select(self._all_entries(), capacity, self.quality_weight, self.temperature))
            return
        self.queues = [
            deque(kcenter_select(queue, self.size_per_class, self.quality_weight, self.temperature))
            for queue in self.queues
        ]

    def add_feature_batch(
        self,
        x,
        probs,
        entropy,
        feature,
        confidence_threshold,
        queue_mode,
        soft_queue_threshold,
        soft_queue_topk,
    ):
        if queue_mode != "hard":
            raise ValueError("Feature-diverse memory currently requires memory_queue_mode=hard")
        entries = self.candidate_entries(
            x,
            probs,
            entropy,
            confidence_threshold,
            queue_mode,
            soft_queue_threshold,
            soft_queue_topk,
        )
        features = _normalized_feature(feature)
        for entry in entries:
            sample_index = int(entry["sequence"] - self.sequence)
            entry["feature"] = features[sample_index].clone()
        self.last_candidate_count = len(entries)
        for entry in entries:
            self.queues[entry["pseudo_label"]].append(entry)
        self.sequence += int(x.size(0))
        self._prune()
        return len(entries)

    def replay_entries(self, balanced, samples_per_class, batch_size, mode, extra_entries=None):
        if extra_entries:
            raise ValueError("Feature-diverse memory does not support temporary adapt-then-predict entries")
        if self.scope == "classwise":
            selected = []
            for queue in self.queues:
                selected.extend(kcenter_select(queue, samples_per_class, self.quality_weight, self.temperature))
        else:
            selected = kcenter_select(self._all_entries(), batch_size, self.quality_weight, self.temperature)
        self.last_replay_pairwise_distance, self.last_replay_min_distance = feature_distance_stats(selected)
        return selected


class DynaMixFeatureDiverseMemoryAffine(
    dynamix_high_trust_memory_affine.DynaMixHighTrustMemoryAffine
):
    """High-trust DynaMixBN with a separate source-free feature memory."""

    def __init__(self, model, optimizer=None, steps=1, episodic=False, label_mode="binary", args=None):
        super().__init__(model, optimizer, steps, episodic, label_mode, args)
        self.feature_memory_scope = str(getattr(args, "feature_memory_scope", "global"))
        self.feature_quality_weight = float(getattr(args, "feature_quality_weight", 0.0))
        self.feature_quality_temperature = float(getattr(args, "feature_quality_temperature", 1.0))
        if self.online_update_mode != "predict_then_adapt":
            raise ValueError("Feature-diverse memory currently requires predict_then_adapt")
        if self.feature_quality_weight < 0.0:
            raise ValueError("feature_quality_weight must be non-negative")
        if self.feature_quality_temperature <= 0.0:
            raise ValueError("feature_quality_temperature must be positive")
        self.memory = FeatureDiverseOnlineMemory(
            self.num_classes,
            self.memory_size_per_class,
            self.feature_memory_scope,
            self.feature_quality_weight,
            self.feature_quality_temperature,
        )

    def add_memory_batch(self, x, probs, entropy, feature=None):
        return self.memory.add_feature_batch(
            x,
            probs,
            entropy,
            feature,
            self.confidence_threshold,
            self.memory_queue_mode,
            self.soft_queue_threshold,
            self.soft_queue_topk,
        )

    def add_diagnostic(self, diagnostic):
        diagnostic["feature_memory_scope"] = self.feature_memory_scope
        diagnostic["feature_quality_weight"] = self.feature_quality_weight
        diagnostic["feature_quality_temperature"] = self.feature_quality_temperature
        diagnostic["feature_memory_candidate_count"] = self.memory.last_candidate_count
        diagnostic["replay_feature_pairwise_distance"] = self.memory.last_replay_pairwise_distance
        diagnostic["replay_feature_min_distance"] = self.memory.last_replay_min_distance
        super().add_diagnostic(diagnostic)


configure_model = dynamix_high_trust_memory_affine.configure_model
collect_params = dynamix_high_trust_memory_affine.collect_params
