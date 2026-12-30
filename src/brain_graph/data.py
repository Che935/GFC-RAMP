from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_selection import RFE
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler


@dataclass
class Cohort:
    config: dict[str, Any]
    fc: np.ndarray
    labels: np.ndarray
    metadata: pd.DataFrame


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    required = ("name", "roi_count", "fc_file", "metadata_file", "label_column",
                "categorical_columns", "continuous_columns", "profiles")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Config {path} is missing keys: {', '.join(missing)}")
    return config


def load_cohort(config: dict[str, Any], data_dir: Path) -> Cohort:
    fc_path = data_dir / config["fc_file"]
    metadata_path = data_dir / config["metadata_file"]
    if not fc_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"Expected {fc_path} and {metadata_path}")
    fc = np.load(fc_path, allow_pickle=False).astype(np.float32, copy=False)
    metadata = pd.read_csv(metadata_path)
    n, roi_count = fc.shape[:2] if fc.ndim == 3 else (0, 0)
    if fc.ndim != 3 or fc.shape != (n, roi_count, roi_count):
        raise ValueError(f"FC must have shape [N, R, R], got {fc.shape}")
    if roi_count != int(config["roi_count"]):
        raise ValueError(f"Configured {config['roi_count']} ROIs but FC has {roi_count}")
    if len(metadata) != n:
        raise ValueError(f"FC has {n} participants but metadata has {len(metadata)} rows")
    if not np.isfinite(fc).all():
        raise ValueError("FC array contains NaN or infinite values")
    if not np.allclose(fc, fc.transpose(0, 2, 1), atol=1e-5, rtol=1e-5):
        raise ValueError("FC matrices must be symmetric")
    label_column = config["label_column"]
    if label_column not in metadata:
        raise ValueError(f"Missing label column {label_column!r}")
    labels = pd.to_numeric(metadata[label_column], errors="raise").to_numpy()
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("The configured binary label column must contain only 0 and 1")
    phenotype_columns = [*config["categorical_columns"], *config["continuous_columns"]]
    missing = [column for column in phenotype_columns if column not in metadata]
    if missing:
        raise ValueError(f"Missing configured phenotype columns: {', '.join(missing)}")
    id_column = config.get("id_column")
    if id_column and id_column in metadata and metadata[id_column].duplicated().any():
        raise ValueError(f"Participant IDs in {id_column!r} must be unique")
    return Cohort(config=config, fc=fc, labels=labels.astype(np.int64), metadata=metadata)


class PhenotypePreprocessor:
    """Train-split-only categorical encoding and continuous imputation/scaling."""

    def __init__(self, categorical: list[str], continuous: list[str]):
        self.categorical = categorical
        self.continuous = continuous
        self.categories: dict[str, list[str]] = {}
        self.medians: dict[str, float] = {}
        self.minimums: dict[str, float] = {}
        self.ranges: dict[str, float] = {}

    def fit_transform(self, frame: pd.DataFrame, train_indices: np.ndarray) -> np.ndarray:
        train = frame.iloc[train_indices]
        encoded: list[np.ndarray] = []
        for column in self.categorical:
            values = train[column].astype("string").fillna("<missing>")
            categories = sorted(values.unique().tolist())
            self.categories[column] = categories
            all_values = frame[column].astype("string").fillna("<missing>")
            encoded.append(np.column_stack([(all_values == category).to_numpy(dtype=np.float32)
                                             for category in categories]))
        for column in self.continuous:
            all_values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
            train_values = all_values[train_indices]
            median = float(np.nanmedian(train_values))
            if not np.isfinite(median):
                raise ValueError(f"Continuous field {column!r} has no finite training values")
            all_values = np.where(np.isfinite(all_values), all_values, median)
            minimum = float(all_values[train_indices].min())
            maximum = float(all_values[train_indices].max())
            value_range = max(maximum - minimum, np.finfo(np.float32).eps)
            self.medians[column] = median
            self.minimums[column] = minimum
            self.ranges[column] = value_range
            encoded.append(((all_values - minimum) / value_range).astype(np.float32)[:, None])
        if not encoded:
            raise ValueError("At least one phenotype input field is required")
        return np.concatenate(encoded, axis=1).astype(np.float32, copy=False)


def select_fc_features(fc: np.ndarray, labels: np.ndarray, train_indices: np.ndarray,
                       feature_count: int, scale_for_rfe: bool) -> tuple[np.ndarray, dict[str, Any]]:
    roi_count = fc.shape[1]
    upper = np.triu_indices(roi_count, k=1)
    edges = np.ascontiguousarray(fc[:, upper[0], upper[1]], dtype=np.float32)
    if feature_count > edges.shape[1]:
        raise ValueError(f"Requested {feature_count} FC features from only {edges.shape[1]} edges")
    scaler = None
    if scale_for_rfe:
        scaler = StandardScaler().fit(edges[train_indices])
        edges = scaler.transform(edges).astype(np.float32)
    estimator = RidgeClassifier(alpha=1.0)
    selector = RFE(estimator, n_features_to_select=feature_count, step=0.1)
    selector.fit(edges[train_indices], labels[train_indices])
    selected = np.flatnonzero(selector.support_)
    return edges[:, selected].astype(np.float32, copy=False), {
        "selected_feature_count": int(selected.size),
        "selected_edge_indices": selected.tolist(),
        "rfe_scaled_from_training": bool(scale_for_rfe),
        "scaler_mean": scaler.mean_.tolist() if scaler is not None else None,
        "scaler_scale": scaler.scale_.tolist() if scaler is not None else None,
    }


def fit_preprocessing(cohort: Cohort, train_indices: np.ndarray,
                      profile: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    phenotype = PhenotypePreprocessor(
        cohort.config["categorical_columns"], cohort.config["continuous_columns"])
    phenotype_features = phenotype.fit_transform(cohort.metadata, train_indices)
    fc_features, selection = select_fc_features(
        cohort.fc, cohort.labels, train_indices, int(profile["features"]),
        bool(cohort.config.get("scale_fc_for_rfe", False)))
    details = {"phenotype_categories": phenotype.categories,
               "phenotype_medians": phenotype.medians,
               "phenotype_minimums": phenotype.minimums,
               "phenotype_ranges": phenotype.ranges,
               "fc_feature_selection": selection}
    return fc_features, phenotype_features, details
