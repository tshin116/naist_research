"""OFTTA adapted from OFTTA/TTA/adapt_algorithm/oftta.py for BatchNorm1d CNNs.

Uses source/batch statistic mixing and T3A-style low-entropy supports.  Labels
are never consumed during adaptation.
"""
from copy import deepcopy
import torch
import torch.nn as nn


class WeightedBatchNorm1d(nn.Module):
    def __init__(self, layer, prior):
        super().__init__()
        self.layer = layer
        self.layer.eval()
        self.prior = float(prior)
        self.source_mean = deepcopy(layer.running_mean.detach())
        self.source_std = deepcopy(torch.sqrt(layer.running_var.detach() + layer.eps))

    def forward(self, x):
        # Channels are dim 1; aggregate batch and temporal axes.
        batch_mean = x.mean((0, 2))
        batch_std = torch.sqrt(x.var((0, 2), unbiased=False) + self.layer.eps)
        mean = self.prior * self.source_mean + (1 - self.prior) * batch_mean.detach()
        std = self.prior * self.source_std + (1 - self.prior) * batch_std.detach()
        y = (x - mean[None, :, None]) / std[None, :, None]
        return y * self.layer.weight[None, :, None] + self.layer.bias[None, :, None]


def replace_batch_norms(model, priors=(0.1, 0.315, 0.99)):
    """Replace BatchNorm1d layers in traversal order with OFTTA weighted BN."""
    index = 0
    # Freeze the original traversal before inserting wrappers.  Otherwise the
    # newly inserted wrapper's retained source BN would be wrapped recursively.
    for parent in tuple(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.BatchNorm1d):
                prior = priors[min(index, len(priors) - 1)]
                setattr(parent, name, WeightedBatchNorm1d(child, prior).to(child.weight.device))
                index += 1
    return model


class OFTTA1D(nn.Module):
    def __init__(self, model, filter_k=25, priors=(0.1, 0.315, 0.99)):
        super().__init__()
        self.model = replace_batch_norms(model, priors)
        self.model.eval()
        self.head = self.model.classifier[-1]
        self.num_classes = self.head.out_features
        supports = self.head.weight.detach().clone()
        logits = self.head(supports)
        self.supports = supports
        self.labels = torch.nn.functional.one_hot(logits.argmax(1), self.num_classes).float()
        self.entropies = self._entropy(logits)
        self.filter_k = filter_k

    @staticmethod
    def _entropy(logits):
        return -(logits.softmax(1) * logits.log_softmax(1)).sum(1)

    @torch.no_grad()
    def forward(self, x):
        _, feature = self.model.forward_with_features(x)
        logits = self.head(feature)
        pseudo = torch.nn.functional.one_hot(logits.argmax(1), self.num_classes).float()
        ent = self._entropy(logits)
        self.supports = torch.cat((self.supports.to(feature.device), feature.detach()))
        self.labels = torch.cat((self.labels.to(feature.device), pseudo))
        self.entropies = torch.cat((self.entropies.to(feature.device), ent.detach()))
        keep = []
        cls = self.labels.argmax(1)
        for c in range(self.num_classes):
            idx = torch.where(cls == c)[0]
            if len(idx): keep.append(idx[torch.argsort(self.entropies[idx])[:self.filter_k]])
        keep = torch.cat(keep)
        self.supports, self.labels, self.entropies = self.supports[keep], self.labels[keep], self.entropies[keep]
        supports = torch.nn.functional.normalize(self.supports, dim=1)
        weights = torch.nn.functional.normalize(supports.T @ self.labels, dim=0)
        return feature @ weights
