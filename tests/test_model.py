from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brain_graph.model import (GraphOfFunctionalConnectomes, dense_graph_edges,
                               participant_affinity, symmetric_normalize)


class ModelSmokeTest(unittest.TestCase):
    def test_full_forward_and_gradients(self) -> None:
        participant_count = 12
        roi_count = 8
        feature_dim = 10
        phenotype_dim = 5
        upper = torch.triu_indices(roi_count, roi_count, offset=1)
        fc = torch.randn(participant_count, roi_count, roi_count)
        fc = (fc + fc.transpose(1, 2)) * 0.5
        features = torch.randn(participant_count, feature_dim)
        phenotype = torch.randn(participant_count, phenotype_dim)
        latent = torch.randn(participant_count, feature_dim)
        affinity = participant_affinity(latent)
        population = symmetric_normalize(affinity)
        edge_index, edge_weight = dense_graph_edges(affinity)
        model = GraphOfFunctionalConnectomes(
            roi_count, feature_dim, phenotype_dim, 8, 4, 1, 1, dropout=0.0)
        logits, outputs = model(fc, features, phenotype, edge_index, edge_weight, population)
        self.assertEqual(tuple(logits.shape), (participant_count, 2))
        self.assertEqual(tuple(outputs["retention"].shape), (participant_count, 1))
        self.assertTrue(torch.isfinite(logits).all())
        logits.square().mean().backward()
        self.assertIsNotNone(model.bottleneck.compress.weight.grad)
        self.assertEqual(outputs["roi_weights"].shape[0], roi_count)


if __name__ == "__main__":
    unittest.main()
