from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv


class PhenotypeVAE(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.mean = nn.Linear(hidden_dim, latent_dim)
        self.log_variance = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
                                     nn.Linear(hidden_dim, input_dim))

    def encode(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(features)
        return self.mean(hidden), self.log_variance(hidden).clamp(-12.0, 8.0)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_variance = self.encode(features)
        sample = mean + torch.exp(0.5 * log_variance) * torch.randn_like(mean)
        return self.decoder(sample), mean, log_variance


def vae_loss(reconstruction: torch.Tensor, target: torch.Tensor,
             mean: torch.Tensor, log_variance: torch.Tensor,
             beta: float) -> torch.Tensor:
    reconstruction_loss = F.mse_loss(reconstruction, target, reduction="sum")
    kl = -0.5 * (1.0 + log_variance - mean.square() - log_variance.exp()).sum()
    return reconstruction_loss + beta * kl


def participant_affinity(latent: torch.Tensor) -> torch.Tensor:
    centered = latent - latent.mean(dim=1, keepdim=True)
    normalized = F.normalize(centered, dim=1, eps=1e-8)
    correlation = normalized @ normalized.T
    distance = (1.0 - correlation).clamp_min(0.0)
    scale = distance.mean().clamp_min(1e-6)
    return torch.exp(-(distance.square()) / (2.0 * scale.square()))


def symmetric_normalize(matrix: torch.Tensor, absolute: bool = False) -> torch.Tensor:
    weights = torch.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    if absolute:
        weights = weights.abs()
    identity = torch.eye(weights.size(-1), dtype=weights.dtype, device=weights.device)
    weights = weights + identity
    degree = weights.sum(dim=-1).clamp_min(1e-8).rsqrt()
    if weights.ndim == 2:
        return degree[:, None] * weights * degree[None, :]
    return degree.unsqueeze(-1) * weights * degree.unsqueeze(-2)


def dense_graph_edges(affinity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    count = affinity.size(0)
    nodes = torch.arange(count, device=affinity.device)
    source = nodes.repeat_interleave(count)
    target = nodes.repeat(count)
    edge_index = torch.stack((source, target), dim=0)
    edge_weight = affinity.reshape(-1, 1)
    return edge_index, edge_weight


class PhenotypeBottleneckAdapter(nn.Module):
    def __init__(self, latent_dim: int, bottleneck_dim: int = 16):
        super().__init__()
        self.compress = nn.Linear(latent_dim, bottleneck_dim)
        self.norm = nn.LayerNorm(bottleneck_dim)
        self.expand = nn.Linear(bottleneck_dim, latent_dim)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.expand(F.gelu(self.norm(self.compress(latent))))


class ROIAlignedPropagation(nn.Module):
    def __init__(self, roi_count: int, hidden_dim: int):
        super().__init__()
        self.roi_projection = nn.Linear(roi_count, hidden_dim, bias=False)
        self.output_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.roi_logits = nn.Parameter(torch.zeros(roi_count))
        self.mix_logits = nn.Parameter(torch.zeros(2))
        self.residual_scale = nn.Parameter(torch.zeros(()))

    def forward(self, fc: torch.Tensor, population: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # FC profiles are preserved as signed inputs. Absolute FC magnitudes
        # define within-participant message weights, as in the manuscript.
        initial = self.roi_projection(fc)
        cross_subject = F.gelu(torch.einsum("ij,jrd->ird", population, initial))
        local_adjacency = symmetric_normalize(fc, absolute=True)
        within_brain = torch.bmm(local_adjacency, cross_subject)
        mix = self.mix_logits.softmax(dim=0)
        regional = mix[0] * initial + mix[1] * within_brain
        roi_weights = self.roi_logits.softmax(dim=0)
        summary = torch.einsum("r,nrd->nd", roi_weights, regional)
        return self.output_projection(summary) * self.residual_scale, roi_weights


class ContinuousRetention(nn.Module):
    def __init__(self, hidden_dim: int, phenotype_dim: int):
        super().__init__()
        self.image_score = nn.Linear(hidden_dim, 1)
        self.condition_projection = nn.Linear(phenotype_dim, hidden_dim)
        self.conditional_score = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim),
                                               nn.GELU(), nn.Linear(hidden_dim, 1))

    def forward(self, image: torch.Tensor, context: torch.Tensor,
                floor: float) -> tuple[torch.Tensor, torch.Tensor]:
        projected = self.condition_projection(context)
        score = self.image_score(image) + self.conditional_score(
            torch.cat((image, projected), dim=-1))
        gate = torch.sigmoid(score)
        return (floor + (1.0 - floor) * gate) * image, gate.squeeze(-1)


class CCRGraphEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 depth: int, phenotype_dim: int, dropout: float, retention_floor: float):
        super().__init__()
        self.input_conv = TransformerConv(input_dim, hidden_dim, edge_dim=1, heads=1, beta=True)
        self.encoder = nn.ModuleList([
            TransformerConv(hidden_dim, hidden_dim, edge_dim=1, heads=1, beta=True)
            for _ in range(depth)
        ])
        self.retention = nn.ModuleList([
            ContinuousRetention(hidden_dim, phenotype_dim) for _ in range(depth)
        ])
        self.decoder = nn.ModuleList([
            TransformerConv(hidden_dim, hidden_dim if layer < depth - 1 else output_dim,
                            edge_dim=1, heads=1, beta=True)
            for layer in range(depth)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(depth)])
        self.dropout = float(dropout)
        self.retention_floor = float(retention_floor)

    def forward(self, features: torch.Tensor, edge_index: torch.Tensor,
                edge_weight: torch.Tensor, context: torch.Tensor,
                regional_residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = F.gelu(self.input_conv(features, edge_index, edge_weight))
        hidden = F.gelu(hidden + regional_residual)
        skips = []
        gates = []
        for layer, (conv, gate_module) in enumerate(zip(self.encoder, self.retention)):
            retained, gate = gate_module(hidden, context, self.retention_floor)
            skips.append(retained)
            gates.append(gate)
            hidden = conv(retained, edge_index, edge_weight)
            hidden = self.norms[layer](F.gelu(hidden))
            hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        for layer, conv in enumerate(self.decoder):
            skip = skips[-1 - layer]
            hidden = hidden + skip
            hidden = conv(hidden, edge_index, edge_weight)
            if layer < len(self.decoder) - 1:
                hidden = self.norms[-1 - layer](F.gelu(hidden))
        return F.dropout(hidden, p=self.dropout, training=self.training), torch.stack(gates, dim=1)


class PhenotypeGraphEncoder(nn.Module):
    def __init__(self, latent_dim: int, hidden_dim: int, output_dim: int,
                 depth: int, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerConv(latent_dim if layer == 0 else hidden_dim,
                            output_dim if layer == depth - 1 else hidden_dim,
                            edge_dim=1, heads=1, beta=True)
            for layer in range(depth)
        ])
        self.dropout = float(dropout)

    def forward(self, context: torch.Tensor, edge_index: torch.Tensor,
                edge_weight: torch.Tensor) -> torch.Tensor:
        hidden = context
        for layer, conv in enumerate(self.layers):
            hidden = conv(hidden, edge_index, edge_weight)
            if layer < len(self.layers) - 1:
                hidden = F.dropout(F.gelu(hidden), p=self.dropout, training=self.training)
        return hidden


class SampleAdaptiveFusion(nn.Module):
    def __init__(self, representation_dim: int, hidden_dim: int = 32,
                 center: float = 0.5, radius: float = 0.25):
        super().__init__()
        if not 0 < center < 1 or not 0 < radius < min(center, 1.0 - center):
            raise ValueError("Fusion center and radius must keep both modality weights positive")
        self.network = nn.Sequential(nn.Linear(3 * representation_dim, hidden_dim),
                                     nn.LayerNorm(hidden_dim), nn.GELU(),
                                     nn.Linear(hidden_dim, 1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        self.center = float(center)
        self.radius = float(radius)

    def forward(self, image: torch.Tensor,
                phenotype: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        summary = torch.cat((image, phenotype, (image - phenotype).abs()), dim=-1)
        weight = self.center + self.radius * torch.tanh(self.network(summary))
        fused = weight * image + (1.0 - weight) * phenotype
        return fused, weight.squeeze(-1)


class GraphOfFunctionalConnectomes(nn.Module):
    def __init__(self, roi_count: int, feature_dim: int, phenotype_input_dim: int,
                 hidden_dim: int, output_dim: int, image_depth: int,
                 phenotype_depth: int, dropout: float, retention_floor: float = 0.15,
                 bottleneck_dim: int = 16, fusion_hidden_dim: int = 32):
        super().__init__()
        self.vae = PhenotypeVAE(phenotype_input_dim, feature_dim)
        self.bottleneck = PhenotypeBottleneckAdapter(feature_dim, bottleneck_dim)
        self.roi_path = ROIAlignedPropagation(roi_count, hidden_dim)
        self.image_encoder = CCRGraphEncoder(feature_dim, hidden_dim, output_dim,
                                             image_depth, feature_dim, dropout,
                                             retention_floor)
        self.phenotype_encoder = PhenotypeGraphEncoder(feature_dim, hidden_dim,
                                                       output_dim, phenotype_depth, dropout)
        self.fusion = SampleAdaptiveFusion(output_dim, fusion_hidden_dim)
        self.classifier = nn.Linear(output_dim, 2)

    def encode_phenotypes(self, phenotype_features: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            latent, _ = self.vae.encode(phenotype_features)
        return latent

    def forward(self, fc: torch.Tensor, fc_features: torch.Tensor,
                phenotype_features: torch.Tensor, edge_index: torch.Tensor,
                edge_weight: torch.Tensor, population: torch.Tensor
                ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        latent = self.encode_phenotypes(phenotype_features)
        context = self.bottleneck(latent)
        regional, roi_weights = self.roi_path(fc, population)
        image, retention = self.image_encoder(fc_features, edge_index, edge_weight,
                                              context, regional)
        phenotype = self.phenotype_encoder(context, edge_index, edge_weight)
        fused, image_weight = self.fusion(image, phenotype)
        return self.classifier(fused), {
            "roi_weights": roi_weights,
            "retention": retention,
            "image_weight": image_weight,
            "image_representation": image,
            "phenotype_representation": phenotype,
        }
