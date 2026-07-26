"""
inference.py — Model loading, normalization, and prediction.
Handles feature reordering at two levels:
  1. Feature-group aliases (e.g. "Pre" → "Pre@Radiomics")
  2. Intra-feature dimension ordering by radiomics feature name
     (e.g. user provides {name: value} dict in any order)
"""

from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np
import torch

from model import build_model

# ── Feature-group aliases ────────────────────────────────────────────────────
_MODEL_ALIASES: Dict[str, Dict[str, List[str]]] = {
    "pre_rad_mlp": {
        "Radiomics": ["Radiomics", "Pre", "pre", "pre_radiomics"],
    },
    "post_rad_mlp": {
        "Radiomics": ["Radiomics", "Post", "post", "post_radiomics"],
    },
    "pre_post_rad_early_fusion": {
        "Pre@Radiomics": ["Pre@Radiomics", "Pre", "pre", "pre_radiomics"],
        "Post@Radiomics": ["Post@Radiomics", "Post", "post", "post_radiomics"],
    },
}


def _resolve_device() -> torch.device:
    """Use CUDA when available, unless NICE_BCX_DEVICE explicitly overrides it."""
    requested = os.getenv("NICE_BCX_DEVICE", "auto").strip().lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "NICE_BCX_DEVICE=cuda was requested, but CUDA is not available. "
                "Use NICE_BCX_DEVICE=cpu or install a CUDA-enabled PyTorch build."
            )
        return torch.device("cuda")
    raise ValueError(
        "NICE_BCX_DEVICE must be one of: auto, cpu, cuda; "
        f"received {requested!r}."
    )


def _resolve_alias(
    expected_feat: str,
    available_keys: List[str],
    aliases: Dict[str, List[str]],
) -> str | None:
    candidates = aliases.get(expected_feat, [expected_feat])
    candidates_lower = [c.lower() for c in candidates]
    for key in available_keys:
        if key.lower() in candidates_lower:
            return key
    return None


def _map_features(
    features_input: Dict[str, np.ndarray | dict],
    expected_features: List[str],
    model_name: str,
) -> List[np.ndarray | dict | None]:
    """Resolve feature-group aliases; returned list matches expected_features order."""
    aliases = _MODEL_ALIASES.get(model_name, {})
    available_keys = list(features_input.keys())
    result = []

    for feat_name in expected_features:
        matched_key = _resolve_alias(feat_name, available_keys, aliases)
        if matched_key is not None:
            result.append(features_input[matched_key])
        elif len(expected_features) == 1 and len(available_keys) == 1:
            result.append(features_input[available_keys[0]])
        else:
            result.append(None)
    return result


class ModelInference:
    """Lightweight inference wrapper for a single model."""

    def __init__(self, model_dir: str, name: str):
        self.name = name
        self.model_dir = model_dir

        with open(os.path.join(model_dir, f"{name}_info.json")) as f:
            self.info = json.load(f)
        with open(os.path.join(model_dir, f"{name}_params.json")) as f:
            self.params = json.load(f)

        self.enabled_features: List[str] = self.info["enabled_features"]
        self.model_type: str = self.info["model_type"]
        self.feat_dims: List[int] = self.info["feat_dims"]

        # Reference feature name order: {group_name: [name0, name1, ...]}
        self.feature_names: Dict[str, List[str]] = self.info.get("feature_names", {})
        # Fast lookup: {group_name: {name: index}}
        # Supports both full names ("Radiomics@original_shape_Elongation")
        # and bare names ("original_shape_Elongation").
        self._name_to_idx: Dict[str, Dict[str, int]] = {}
        for grp, names in self.feature_names.items():
            lookup: Dict[str, int] = {}
            for i, n in enumerate(names):
                lookup[n] = i                     # full: Radiomics@xxx
                if "@" in n:
                    lookup[n.split("@", 1)[1]] = i  # bare: xxx
            self._name_to_idx[grp] = lookup

        # Normalization stats
        stats = np.load(os.path.join(model_dir, f"{name}_stats.npz"))
        self.means: Dict[str, np.ndarray] = {}
        self.stds: Dict[str, np.ndarray] = {}
        for feat in self.enabled_features:
            self.means[feat] = stats[feat].astype(np.float32)
            self.stds[feat] = stats[f"{feat}_std"].astype(np.float32)

        # Always deserialize safely on CPU, then place both model and inputs on
        # the selected inference device. This also supports CUDA checkpoints on
        # machines where CUDA is unavailable.
        self.device = _resolve_device()
        self.model = build_model(
            self.model_type, self.feat_dims, self.params
        ).to(self.device)
        ckpt = torch.load(
            os.path.join(model_dir, f"{name}.pt"),
            map_location="cpu", weights_only=False,
        )
        self.model.load_state_dict(ckpt)
        self.model.eval()

    # ── Normalization ───────────────────────────────────────────────────────

    def _normalize(self, feature: np.ndarray, feat_name: str) -> np.ndarray:
        arr = feature.astype(np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return (arr - self.means[feat_name]) / self.stds[feat_name]

    # ── Intra-feature reordering ────────────────────────────────────────────

    def _reorder_feature_values(
        self, feat_group: str, raw: np.ndarray | dict
    ) -> np.ndarray:
        """Convert user input for one feature group into a correctly-ordered
        float32 array of the expected dimension.

        ``raw`` may be:
          - np.ndarray / list → assumed already in training order
          - dict {name: value}  → reordered to match self.feature_names[feat_group]
        """
        expected_dim = self.feat_dims[
            self.enabled_features.index(feat_group)
        ]

        if isinstance(raw, dict):
            # Name→value mapping — reorder to training order
            ref_names = self.feature_names.get(feat_group, [])
            name_to_idx = self._name_to_idx.get(feat_group, {})
            if not name_to_idx:
                # No reference names stored — fall back to array conversion
                raw = list(raw.values())

            arr = np.zeros(expected_dim, dtype=np.float32)
            for name, val in raw.items():
                idx = name_to_idx.get(name)
                if idx is not None:
                    arr[idx] = float(val)
                # Unknown names are silently ignored (could be extra metadata)
            return arr
        else:
            # Array / list — assume training order
            arr = np.asarray(raw, dtype=np.float32)
            if arr.shape != (expected_dim,):
                raise ValueError(
                    f"Feature '{feat_group}': expected shape ({expected_dim},), "
                    f"got {arr.shape}"
                )
            return arr

    # ── Main feature processing ─────────────────────────────────────────────

    def _reorder_features(
        self, features_input: Dict[str, np.ndarray | dict]
    ) -> List[np.ndarray]:
        """Resolve aliases, reorder intra-feature dimensions, normalize."""
        mapped = _map_features(features_input, self.enabled_features, self.name)
        result = []
        for i, (raw, feat_name) in enumerate(zip(mapped, self.enabled_features)):
            if raw is not None:
                arr = self._reorder_feature_values(feat_name, raw)
                result.append(self._normalize(arr, feat_name))
            else:
                result.append(np.zeros(self.feat_dims[i], dtype=np.float32))
        return result

    # ── Prediction ──────────────────────────────────────────────────────────

    @torch.no_grad()
    def predict_one(
        self, features_input: Dict[str, np.ndarray | dict]
    ) -> float:
        arrays = self._reorder_features(features_input)
        tensors = [
            torch.from_numpy(a).unsqueeze(0).to(self.device) for a in arrays
        ]
        mask = torch.ones(
            1, len(self.feat_dims), dtype=torch.bool, device=self.device
        )
        logits = self.model(tensors, mask)
        return torch.sigmoid(logits).item()

    @torch.no_grad()
    def predict_batch(
        self, features_list: List[Dict[str, np.ndarray | dict]]
    ) -> List[float]:
        if not features_list:
            return []

        batch_arrays = [[] for _ in self.feat_dims]
        for fi in features_list:
            reordered = self._reorder_features(fi)
            for i, arr in enumerate(reordered):
                batch_arrays[i].append(torch.from_numpy(arr))

        batched = [torch.stack(a).to(self.device) for a in batch_arrays]
        mask = torch.ones(
            len(features_list),
            len(self.feat_dims),
            dtype=torch.bool,
            device=self.device,
        )
        logits = self.model(batched, mask)
        return torch.sigmoid(logits).tolist()


class InferenceService:
    """Manages all three models: pre, post, fusion (pre+post)."""

    def __init__(self, model_dir: str):
        self.models: Dict[str, ModelInference] = {}
        for name in ["pre_rad_mlp", "post_rad_mlp", "pre_post_rad_early_fusion"]:
            p = os.path.join(model_dir, f"{name}.pt")
            if not os.path.isfile(p):
                continue
            try:
                self.models[name] = ModelInference(model_dir, name)
            except Exception as e:
                print(f"[WARN] Failed to load model '{name}': {e}")

        if not self.models:
            raise RuntimeError("No models loaded. Check model_dir contents.")

    @property
    def available_models(self) -> List[str]:
        return list(self.models.keys())

    @staticmethod
    def _convert(data: dict) -> Dict[str, np.ndarray | dict]:
        result: Dict[str, np.ndarray | dict] = {}
        for k, v in data.items():
            if isinstance(v, dict):
                result[k] = v  # pass through as dict for name-based reordering
            elif isinstance(v, np.ndarray):
                result[k] = v.astype(np.float32)
            else:
                result[k] = np.array(v, dtype=np.float32)
        return result

    def predict_pre(self, data: dict) -> float:
        return self.models["pre_rad_mlp"].predict_one(self._convert(data))

    def predict_post(self, data: dict) -> float:
        return self.models["post_rad_mlp"].predict_one(self._convert(data))

    def predict_fusion(self, data: dict) -> float:
        return self.models["pre_post_rad_early_fusion"].predict_one(self._convert(data))

    def predict_batch_pre(self, samples: List[dict]) -> List[float]:
        return self.models["pre_rad_mlp"].predict_batch([self._convert(s) for s in samples])

    def predict_batch_post(self, samples: List[dict]) -> List[float]:
        return self.models["post_rad_mlp"].predict_batch([self._convert(s) for s in samples])

    def predict_batch_fusion(self, samples: List[dict]) -> List[float]:
        return self.models["pre_post_rad_early_fusion"].predict_batch([self._convert(s) for s in samples])
