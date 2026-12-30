from __future__ import annotations

import argparse
import json
import random
import secrets
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from .data import Cohort, fit_preprocessing, load_cohort, load_config
from .model import (GraphOfFunctionalConnectomes, dense_graph_edges, participant_affinity,
                    symmetric_normalize, vae_loss)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Graph of Functional Connectomes on one cohort")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/latest"))
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--seed", type=int,
                        help="Optional seed. If omitted, a new seed is drawn at runtime.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-epochs", type=int,
                        help="Optional classifier epoch cap applied to every profile")
    parser.add_argument("--patience", type=int,
                        help="Optional classifier early-stopping patience")
    parser.add_argument("--smoke", action="store_true",
                        help="Run a short synthetic-data validation without cohort files")
    return parser.parse_args()


def set_random_state(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def write_json(path: Path, content: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(content, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def fit_vae(features: torch.Tensor, train_indices: np.ndarray,
            val_indices: np.ndarray, latent_dim: int, device: torch.device,
            max_epochs: int = 3000, patience: int = 100,
            beta: float = 0.1) -> dict[str, torch.Tensor]:
    from .model import PhenotypeVAE

    model = PhenotypeVAE(features.shape[1], latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_state: dict[str, torch.Tensor] | None = None
    best_loss = float("inf")
    wait = 0
    train = torch.as_tensor(train_indices, dtype=torch.long, device=device)
    validation = torch.as_tensor(val_indices, dtype=torch.long, device=device)
    for _ in range(max_epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        reconstruction, mean, log_variance = model(features[train])
        loss = vae_loss(reconstruction, features[train], mean, log_variance, beta)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            mean, log_variance = model.encode(features[validation])
            reconstruction = model.decoder(mean)
            validation_loss = float(vae_loss(
                reconstruction, features[validation], mean, log_variance, beta).item())
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
        if wait >= patience:
            break
    if best_state is None:
        raise RuntimeError("VAE training did not produce a finite validation checkpoint")
    return best_state


def prepare_tensors(cohort: Cohort, train_indices: np.ndarray, profile: dict[str, Any],
                    device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                                   torch.Tensor, dict[str, Any]]:
    fc_features, phenotype_features, detail = fit_preprocessing(cohort, train_indices, profile)
    fc = torch.as_tensor(cohort.fc, dtype=torch.float32, device=device)
    selected = torch.as_tensor(fc_features, dtype=torch.float32, device=device)
    phenotype = torch.as_tensor(phenotype_features, dtype=torch.float32, device=device)
    labels = torch.as_tensor(cohort.labels, dtype=torch.long, device=device)
    return fc, selected, phenotype, labels, detail


def make_model(cohort: Cohort, profile: dict[str, Any], phenotype_dim: int,
               device: torch.device) -> GraphOfFunctionalConnectomes:
    return GraphOfFunctionalConnectomes(
        roi_count=int(cohort.config["roi_count"]),
        feature_dim=int(profile["features"]),
        phenotype_input_dim=phenotype_dim,
        hidden_dim=int(profile["hidden"]),
        output_dim=16,
        image_depth=int(profile["image_depth"]),
        phenotype_depth=int(profile["phenotype_depth"]),
        dropout=float(profile["dropout"]),
    ).to(device)


def dropout_graph(edge_index: torch.Tensor, edge_weight: torch.Tensor,
                  probability: float) -> tuple[torch.Tensor, torch.Tensor]:
    if probability <= 0:
        return edge_index, edge_weight
    self_edges = edge_index[0] == edge_index[1]
    keep = torch.rand(edge_weight.size(0), device=edge_weight.device) >= probability
    keep |= self_edges
    return edge_index[:, keep], edge_weight[keep]


def calculate_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    predicted = (probabilities >= 0.5).astype(np.int64)
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "auc": float(roc_auc_score(labels, probabilities)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
    }


def train_candidate(cohort: Cohort, profile: dict[str, Any],
                    train_indices: np.ndarray, val_indices: np.ndarray,
                    test_indices: np.ndarray, device: torch.device,
                    max_epochs_override: int | None,
                    patience_override: int | None) -> dict[str, Any]:
    fc, selected, phenotype, labels, preprocessing = prepare_tensors(
        cohort, train_indices, profile, device)
    vae_checkpoint = fit_vae(
        phenotype, train_indices, val_indices, int(profile["features"]), device,
        max_epochs=int(profile.get("vae_max_epochs", 3000)),
        patience=int(profile.get("vae_patience", 100)))
    model = make_model(cohort, profile, phenotype.shape[1], device)
    model.vae.load_state_dict(vae_checkpoint)
    model.vae.eval()
    for parameter in model.vae.parameters():
        parameter.requires_grad_(False)

    with torch.no_grad():
        latent, _ = model.vae.encode(phenotype)
        affinity = participant_affinity(latent)
        population = symmetric_normalize(affinity)
        edge_index, edge_weight = dense_graph_edges(affinity)

    train_tensor = torch.as_tensor(train_indices, dtype=torch.long, device=device)
    val_tensor = torch.as_tensor(val_indices, dtype=torch.long, device=device)
    test_tensor = torch.as_tensor(test_indices, dtype=torch.long, device=device)
    optimizer = torch.optim.Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=float(profile["learning_rate"]), weight_decay=float(profile["weight_decay"]))
    epoch_limit = max_epochs_override or int(profile["max_epochs"])
    patience = patience_override or int(profile["patience"])
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    wait = 0
    history: list[dict[str, float]] = []
    for epoch in range(epoch_limit):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_edges, train_weights = dropout_graph(edge_index, edge_weight, 0.3)
        logits, _ = model(fc, selected, phenotype, train_edges, train_weights, population)
        loss = F.cross_entropy(logits[train_tensor], labels[train_tensor])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            validation_logits, _ = model(fc, selected, phenotype,
                                         edge_index, edge_weight, population)
            validation_loss = float(F.cross_entropy(
                validation_logits[val_tensor], labels[val_tensor]).item())
        history.append({"epoch": float(epoch + 1), "validation_cross_entropy": validation_loss})
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch + 1
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
        if wait >= patience:
            break
    if best_state is None:
        raise RuntimeError(f"No validation checkpoint was produced for profile {profile['name']}")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits, explanation = model(fc, selected, phenotype, edge_index, edge_weight, population)
        probabilities = logits[test_tensor].softmax(dim=-1)[:, 1].cpu().numpy()
        validation_probabilities = logits[val_tensor].softmax(dim=-1)[:, 1].cpu().numpy()
    validation_metrics = calculate_metrics(cohort.labels[val_indices], validation_probabilities)
    test_metrics = calculate_metrics(cohort.labels[test_indices], probabilities)
    return {
        "profile": profile["name"],
        "profile_config": profile,
        "best_epoch": best_epoch,
        "validation_cross_entropy": best_loss,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "test_indices": test_indices.tolist(),
        "test_labels": cohort.labels[test_indices].tolist(),
        "test_probabilities": probabilities.tolist(),
        "roi_weights": explanation["roi_weights"].cpu().tolist(),
        "preprocessing": preprocessing,
        "history": history,
    }


def summarize(folds: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    metrics = folds[0]["test_metrics"].keys()
    summary = {}
    for metric in metrics:
        values = np.asarray([fold["test_metrics"][metric] for fold in folds], dtype=float)
        summary[metric] = {"mean": float(values.mean()),
                           "sample_sd": float(values.std(ddof=1)) if values.size > 1 else 0.0}
    return summary


def make_smoke_cohort() -> Cohort:
    generator = np.random.default_rng()
    participant_count = 40
    roi_count = 8
    upper = np.triu_indices(roi_count, k=1)
    fc = np.zeros((participant_count, roi_count, roi_count), dtype=np.float32)
    edges = generator.normal(size=(participant_count, len(upper[0]))).astype(np.float32)
    fc[:, upper[0], upper[1]] = edges
    fc[:, upper[1], upper[0]] = edges
    import pandas as pd

    metadata = pd.DataFrame({
        "label": np.tile(np.asarray([0, 1]), participant_count // 2),
        "participant_id": [f"synthetic-{index}" for index in range(participant_count)],
        "site": np.tile(np.asarray(["site-a", "site-b"]), participant_count // 2),
        "sex": np.tile(np.asarray([0, 1]), participant_count // 2),
        "age": generator.normal(30.0, 6.0, participant_count),
    })
    config = {"name": "Synthetic", "roi_count": roi_count,
              "categorical_columns": ["site", "sex"], "continuous_columns": ["age"],
              "scale_fc_for_rfe": True, "profiles": [{
                  "name": "Smoke", "features": 12, "hidden": 8,
                  "image_depth": 1, "phenotype_depth": 1,
                  "learning_rate": 0.001, "weight_decay": 0.0,
                  "dropout": 0.0, "max_epochs": 2, "patience": 2,
                  "vae_max_epochs": 4, "vae_patience": 2,
              }]}
    return Cohort(config, fc, metadata["label"].to_numpy(dtype=np.int64), metadata)


def run(args: argparse.Namespace) -> dict[str, Any]:
    seed = args.seed if args.seed is not None else secrets.randbelow(2**31 - 1)
    set_random_state(seed)
    device = choose_device(args.device)
    if args.smoke:
        cohort = make_smoke_cohort()
        fold_count = min(args.folds, 2)
    else:
        if args.config is None or args.data_dir is None:
            raise ValueError("--config and --data-dir are required unless --smoke is used")
        cohort = load_cohort(load_config(args.config), args.data_dir)
        fold_count = args.folds
    if fold_count < 2 or fold_count > int(np.bincount(cohort.labels).min()):
        raise ValueError("Fold count must be at least 2 and no larger than the minority-class count")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 8)))
    splitter = StratifiedKFold(n_splits=fold_count, shuffle=True, random_state=seed)
    fold_records: list[dict[str, Any]] = []
    for fold_number, (pool, test_indices) in enumerate(
            splitter.split(np.zeros(len(cohort.labels)), cohort.labels), start=1):
        train_indices, val_indices = train_test_split(
            pool, test_size=1.0 / 9.0, stratify=cohort.labels[pool],
            random_state=(seed + fold_number) % (2**32 - 1))
        candidates = []
        for profile in cohort.config["profiles"]:
            result = train_candidate(
                cohort, profile, train_indices, val_indices, test_indices, device,
                args.max_epochs, args.patience)
            candidates.append(result)
        selected = min(candidates, key=lambda result: result["validation_cross_entropy"])
        fold_record = {
            "fold": fold_number,
            "train_indices": train_indices.tolist(),
            "validation_indices": val_indices.tolist(),
            "test_indices": test_indices.tolist(),
            "candidate_validation_cross_entropy": {
                result["profile"]: result["validation_cross_entropy"] for result in candidates
            },
            "selected": selected,
        }
        fold_records.append(fold_record)
        write_json(args.output_dir / f"fold_{fold_number:02d}.json", fold_record)
        print(f"{cohort.config['name']} fold {fold_number}/{fold_count}: "
              f"selected {selected['profile']} with validation CE "
              f"{selected['validation_cross_entropy']:.5f}", flush=True)
    selected_folds = [record["selected"] for record in fold_records]
    result = {
        "cohort": cohort.config["name"],
        "seed": seed,
        "fold_count": fold_count,
        "device": str(device),
        "transductive_graph": True,
        "phenotype_inputs": {
            "categorical": cohort.config["categorical_columns"],
            "continuous": cohort.config["continuous_columns"],
        },
        "summary": summarize(selected_folds),
        "folds": fold_records,
    }
    write_json(args.output_dir / "results.json", result)
    print(json.dumps(result["summary"], indent=2), flush=True)
    return result


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
