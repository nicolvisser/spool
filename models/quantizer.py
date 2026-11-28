"""Spherical k-means quantizer, silence collapsing, and OPT-125M loader."""

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class QuantizerConfig:
    d_model: int = 1024
    """Dimension of the features."""

    n_clusters: int = 10000
    """Number of raw k-means clusters (before silence collapse)."""


class SphericalKMeans(nn.Module):
    def __init__(self, n_clusters: int, d_model: int):
        super().__init__()
        self.n_clusters = n_clusters
        self.d_model = d_model
        self.codebook = nn.Parameter(
            torch.zeros(n_clusters, d_model),
            requires_grad=False,
        )

    def forward(
        self,
        features: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, sequence_length, feature_dim = features.shape
        flat = features.reshape(-1, feature_dim)
        normalized = F.normalize(flat, p=2.0, dim=1)
        similarity = normalized @ self.codebook.t()
        indices = similarity.argmax(dim=1).view(batch_size, sequence_length)

        if padding_mask is not None:
            indices = indices.masked_fill(padding_mask, -1)

        return indices

    def save_pretrained(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": {"n_clusters": self.n_clusters, "d_model": self.d_model},
                "state_dict": self.state_dict(),
            },
            path,
        )

    @classmethod
    def from_pretrained(cls, path: str | Path) -> "SphericalKMeans":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(**checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])

        with torch.no_grad():
            model.codebook.copy_(F.normalize(model.codebook, p=2.0, dim=1))

        model.eval()
        return model


def load_silences(path: str | Path) -> torch.Tensor:
    """Load the boolean silence-cluster mask."""
    silences = torch.load(path, weights_only=True, map_location="cpu")
    assert isinstance(silences, torch.Tensor) and silences.ndim == 1, (
        f"{path} must contain a 1-D boolean tensor"
    )
    return silences.to(torch.bool)


def load_sil_token_id(checkpoint_dir: str | Path) -> int:
    """Read the collapsed SIL id (= number of speech clusters) from a checkpoint dir."""
    silences = load_silences(Path(checkpoint_dir) / FeatureQuantizer.SILENCES_FILENAME)
    return int((~silences).sum().item())


def build_silence_collapse_mapping(silences: torch.Tensor) -> torch.Tensor:
    """Build ZeroSyl-style silence-collapse remapping via ``torch.argsort``."""
    silences = silences.bool().view(-1)
    n = int(silences.numel())
    n_speech = int((~silences).sum().item())
    if n_speech == n:
        return torch.arange(n, dtype=torch.long)
    if n_speech == 0:
        return torch.zeros(n, dtype=torch.long)

    order = torch.argsort(silences)
    sil = int(torch.argmax(silences[order].long()).item())
    mapping = torch.empty(n, dtype=torch.long)
    mapping[order] = torch.arange(n, dtype=torch.long)
    mapping[mapping > sil] = sil
    return mapping


class FeatureQuantizer(nn.Module):
    """L2 -> spherical k-means -> silence collapse."""

    KMEANS_FILENAME = "kmeans.pt"
    SILENCES_FILENAME = "silences.pt"
    MAPPING_FILENAME = "mapping.pt"

    def __init__(
        self,
        cfg: QuantizerConfig | None = None,
        *,
        kmeans: SphericalKMeans | None = None,
        silences: torch.Tensor | None = None,
        mapping: torch.Tensor | None = None,
    ):
        super().__init__()
        cfg = cfg or QuantizerConfig()
        self.kmeans = kmeans or SphericalKMeans(cfg.n_clusters, cfg.d_model)
        if silences is None:
            silences = torch.zeros(self.kmeans.n_clusters, dtype=torch.bool)
        silences = silences.to(torch.bool)
        assert silences.numel() == self.kmeans.n_clusters, (
            f"Silence mask length {silences.numel()} does not match "
            f"number of clusters {self.kmeans.n_clusters}"
        )

        n_speech = int((~silences).sum().item())
        if mapping is None:
            mapping = build_silence_collapse_mapping(silences)
        else:
            mapping = mapping.long().view(-1)
            assert mapping.numel() == silences.numel(), (
                f"Mapping length {mapping.numel()} does not match "
                f"number of clusters {silences.numel()}"
            )
            expected_max = (
                n_speech if n_speech < silences.numel() else silences.numel() - 1
            )
            assert int(mapping.max().item()) == expected_max, (
                f"Mapping max id {int(mapping.max().item())} != expected "
                f"{expected_max} (n_speech={n_speech})"
            )
        self.register_buffer("silences", silences)
        self.register_buffer("mapping", mapping)
        self.n_speech_clusters = n_speech

        self.cfg = QuantizerConfig(
            d_model=self.kmeans.d_model,
            n_clusters=self.kmeans.n_clusters,
        )

    @property
    def sil_token_id(self) -> int:
        """Collapsed SIL id (= number of speech clusters)."""
        return self.n_speech_clusters

    @property
    def n_units(self) -> int:
        """Size of the collapsed unit vocabulary (speech clusters + SIL)."""
        return self.n_speech_clusters + 1

    def forward(
        self,
        features: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return collapsed token indices (B, T); SIL is ``n_speech``, padding is -1."""
        if features.ndim == 2:
            features = features.unsqueeze(0)
            if padding_mask is not None:
                padding_mask = padding_mask.unsqueeze(0)

        transformed = F.normalize(features, p=2.0, dim=-1)
        indices = self.kmeans(transformed, padding_mask=None)
        indices = self.mapping[indices]

        if padding_mask is not None:
            indices = indices.masked_fill(padding_mask, -1)

        return indices

    def save_pretrained(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.kmeans.save_pretrained(directory / self.KMEANS_FILENAME)
        torch.save(self.silences.cpu(), directory / self.SILENCES_FILENAME)
        torch.save(self.mapping.cpu(), directory / self.MAPPING_FILENAME)

    @classmethod
    def from_pretrained(cls, directory: str | Path) -> "FeatureQuantizer":
        directory = Path(directory)
        kmeans = SphericalKMeans.from_pretrained(directory / cls.KMEANS_FILENAME)
        silences_path = directory / cls.SILENCES_FILENAME
        assert silences_path.is_file(), f"Missing {silences_path}"
        silences = load_silences(silences_path)
        mapping_path = directory / cls.MAPPING_FILENAME
        mapping = None
        if mapping_path.is_file():
            mapping = torch.load(mapping_path, weights_only=True, map_location="cpu")
            assert isinstance(mapping, torch.Tensor), (
                f"{mapping_path} must contain a 1-D long tensor"
            )
        cfg = QuantizerConfig(
            d_model=kmeans.d_model,
            n_clusters=kmeans.n_clusters,
        )
        model = cls(cfg, kmeans=kmeans, silences=silences, mapping=mapping)
        model.eval()
        return model


def collapse_consecutive_sil_tensor(
    tokens: torch.Tensor, sil_token_id: int
) -> torch.Tensor:
    """Merge consecutive SIL tokens into a single SIL token."""
    if tokens.numel() <= 1:
        return tokens
    repeated_sil = (tokens[1:] == tokens[:-1]) & (tokens[1:] == sil_token_id)
    keep = torch.ones(tokens.shape[0], dtype=torch.bool, device=tokens.device)
    keep[1:] = ~repeated_sil
    return tokens[keep]


def load_opt_lm(checkpoint_path: str | Path) -> "OPTForCausalLM":
    """Load a trained spoken OPT-125M language model checkpoint."""
    from transformers import OPTConfig, OPTForCausalLM

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = OPTConfig(**checkpoint["cfg"])
    model = OPTForCausalLM(cfg)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model
