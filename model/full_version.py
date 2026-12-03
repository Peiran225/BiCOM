"""Full-version audio/visual ResNet template with cross-modal attention.

This module primarily follows the architecture boundary of
``model.simplified_mask``.  It also exposes model-specific, whole-validation
embedding diagnostics; dataset loading, bilevel optimizers, inner/outer
updates, checkpointing, and experiment runners remain elsewhere.

The current registry contains AV-MNIST, CREMA-D, RAVDESS, Kinetics-Sounds
IEMF31, and CMU-MOSI.  All real modalities are always required.  A ResNet-18
can exchange intermediate representations after any residual stage, while the
CMU-MOSI sequence model can exchange representations after any of its four
Transformer blocks.  The ``none`` location keeps the same paired-input
BiLevel model and concat head while disabling only the cross-attention
operation.

Audio tokens retain spectrogram time and pool frequency.  Visual tokens retain
a compact spatial grid for every frame.  CREMA-D currently supplies one frame,
whereas RAVDESS supplies ten uniformly sampled frames; the same tokenization
therefore represents space for CREMA-D and space-time for RAVDESS.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.utils.resnet import resnet18


MODALITY_ORDER = ("audio", "visual")
CROSS_ATTENTION_LOCATIONS = ("none", "layer1", "layer2", "layer3", "layer4")
SEQUENCE_MODALITY_ORDER = ("text", "audio")
SEQUENCE_CROSS_ATTENTION_LOCATIONS = (
    "none",
    "block1",
    "block2",
    "block3",
    "block4",
)
_RESNET_STAGES = ("layer1", "layer2", "layer3", "layer4")
_RESNET_STAGE_CHANNELS = {
    "layer1": 64,
    "layer2": 128,
    "layer3": 256,
    "layer4": 512,
}


def _validate_cross_attention_location(value: str) -> str:
    location = str(value).lower()
    if location not in CROSS_ATTENTION_LOCATIONS:
        raise ValueError(
            "cross_attention_after must be one of {}; got {!r}".format(
                CROSS_ATTENTION_LOCATIONS,
                value,
            )
        )
    return location


def _validate_embedding_pair(
    audio_embeddings: torch.Tensor,
    visual_embeddings: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Validate and dtype-align paired modality embeddings.

    The alignment diagnostics compare rows sample-by-sample, so the tensors
    must have exactly the same two-dimensional shape.  Half precision is
    promoted before the 512 x 512 covariance products to keep validation
    diagnostics numerically stable.
    """

    if not isinstance(audio_embeddings, torch.Tensor) or not isinstance(
        visual_embeddings, torch.Tensor
    ):
        raise TypeError("audio and visual embeddings must be torch tensors")
    if audio_embeddings.ndim != 2 or visual_embeddings.ndim != 2:
        raise ValueError("audio and visual embeddings must both have shape [N, D]")
    if audio_embeddings.shape != visual_embeddings.shape:
        raise ValueError(
            "paired audio/visual embedding shapes must match; got {} and {}".format(
                tuple(audio_embeddings.shape), tuple(visual_embeddings.shape)
            )
        )
    if audio_embeddings.size(0) <= 0:
        raise ValueError("embedding batches must contain at least one sample")
    if audio_embeddings.size(1) <= 0:
        raise ValueError("embedding dimension must be positive")
    if audio_embeddings.device != visual_embeddings.device:
        raise ValueError("audio and visual embeddings must be on the same device")
    if (
        not audio_embeddings.is_floating_point()
        or not visual_embeddings.is_floating_point()
    ):
        raise TypeError("audio and visual embeddings must be floating point")
    if not bool(torch.isfinite(audio_embeddings).all().item()) or not bool(
        torch.isfinite(visual_embeddings).all().item()
    ):
        raise ValueError("audio and visual embeddings must contain only finite values")

    dtype = torch.promote_types(audio_embeddings.dtype, visual_embeddings.dtype)
    if dtype in (torch.float16, torch.bfloat16):
        dtype = torch.float32
    return audio_embeddings.to(dtype=dtype), visual_embeddings.to(dtype=dtype)


def _feature_space_linear_cka_from_centered(
    audio_centered: torch.Tensor,
    visual_centered: torch.Tensor,
    *,
    eps: float,
) -> torch.Tensor:
    """Compute feature-space linear CKA from column-centered features."""

    cross = audio_centered.transpose(0, 1) @ visual_centered
    self_audio = audio_centered.transpose(0, 1) @ audio_centered
    self_visual = visual_centered.transpose(0, 1) @ visual_centered

    numerator = torch.linalg.matrix_norm(cross, ord="fro").square()
    # Linear CKA uses a product here.  A subtraction would be zero for two
    # equally scaled views and can be negative, so it is not a valid CKA
    # normalization.
    denominator = torch.linalg.matrix_norm(
        self_audio, ord="fro"
    ) * torch.linalg.matrix_norm(self_visual, ord="fro")
    if float(denominator.detach().item()) <= float(eps):
        # Constant representations have undefined CKA.  Returning a finite
        # zero keeps JSONL and W&B records valid while still indicating that
        # no centered alignment signal is present.
        return numerator.new_zeros(())
    return numerator / denominator


def linear_cka(
    audio_embeddings: torch.Tensor,
    visual_embeddings: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Feature-space linear CKA over one complete sample collection.

    This function intentionally operates on ``[N, D]`` features and forms
    only ``D x D`` products.  It must be called after all validation batches
    have been concatenated; averaging per-batch CKA values is not equivalent.
    """

    if not math.isfinite(float(eps)) or float(eps) <= 0:
        raise ValueError("eps must be finite and positive")
    audio, visual = _validate_embedding_pair(audio_embeddings, visual_embeddings)
    if audio.size(0) < 2:
        raise ValueError("linear CKA requires at least two samples")
    audio_centered = audio - audio.mean(dim=0, keepdim=True)
    visual_centered = visual - visual.mean(dim=0, keepdim=True)
    return _feature_space_linear_cka_from_centered(
        audio_centered,
        visual_centered,
        eps=float(eps),
    )


def _residualize_class_means(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Subtract each sample's label-conditional embedding mean."""

    residuals = torch.empty_like(embeddings)
    for label in torch.unique(labels, sorted=True):
        members = labels == label
        residuals[members] = embeddings[members] - embeddings[members].mean(
            dim=0, keepdim=True
        )
    return residuals


def compute_representation_alignment_metrics(
    audio_all: torch.Tensor,
    visual_all: torch.Tensor,
    labels_all: torch.Tensor,
    *,
    cka_eps: float = 1e-12,
    cosine_eps: float = 1e-8,
) -> Dict[str, float]:
    """Compute full-validation audio/visual representation diagnostics.

    Inputs are detached and evaluated together on CPU in float64.  The return
    values are plain Python numbers so they can be embedded directly under an
    epoch's ``validation.representation_alignment`` JSON object and mirrored
    to experiment trackers.
    """

    if not isinstance(labels_all, torch.Tensor):
        raise TypeError("labels_all must be a torch tensor")
    if labels_all.ndim != 1:
        raise ValueError("labels_all must have shape [N]")
    if labels_all.is_floating_point() or labels_all.is_complex():
        raise TypeError("labels_all must use an integer dtype")
    if not math.isfinite(float(cka_eps)) or float(cka_eps) <= 0:
        raise ValueError("cka_eps must be finite and positive")
    if not math.isfinite(float(cosine_eps)) or float(cosine_eps) <= 0:
        raise ValueError("cosine_eps must be finite and positive")

    audio, visual = _validate_embedding_pair(audio_all, visual_all)
    if audio.size(0) < 2:
        raise ValueError("alignment diagnostics require at least two samples")
    if labels_all.size(0) != audio.size(0):
        raise ValueError("labels_all length must match the embedding sample count")

    # The validation set is small for CREMA-D (N=670).  CPU float64 uses only
    # a few MiB here and prevents metric values from depending on AMP mode.
    audio = audio.detach().to(device="cpu", dtype=torch.float64)
    visual = visual.detach().to(device="cpu", dtype=torch.float64)
    labels = labels_all.detach().to(device="cpu", dtype=torch.long)

    audio_centered = audio - audio.mean(dim=0, keepdim=True)
    visual_centered = visual - visual.mean(dim=0, keepdim=True)
    overall_cka = _feature_space_linear_cka_from_centered(
        audio_centered,
        visual_centered,
        eps=float(cka_eps),
    )

    audio_within_class = _residualize_class_means(audio, labels)
    visual_within_class = _residualize_class_means(visual, labels)
    within_class_cka = linear_cka(
        audio_within_class,
        visual_within_class,
        eps=cka_eps,
    )

    paired_cosine = F.cosine_similarity(
        audio,
        visual,
        dim=1,
        eps=float(cosine_eps),
    )
    paired_centered_cosine = F.cosine_similarity(
        audio_centered,
        visual_centered,
        dim=1,
        eps=float(cosine_eps),
    )

    return {
        "linear_cka": float(overall_cka.item()),
        "linear_cka_within_class": float(within_class_cka.item()),
        "cosine_paired_mean": float(paired_cosine.mean().item()),
        # Validation is the complete population being described, so use the
        # population standard deviation (unbiased=False), including for N=2.
        "cosine_paired_std": float(paired_cosine.std(unbiased=False).item()),
        "cosine_centered_mean": float(paired_centered_cosine.mean().item()),
        "cosine_centered_std": float(
            paired_centered_cosine.std(unbiased=False).item()
        ),
        "num_samples": int(audio.size(0)),
        "embedding_dim": int(audio.size(1)),
    }


class ValidationEmbeddingAccumulator:
    """Collect validation embeddings in loader order and compute once.

    ``update`` performs no CKA calculation.  Every batch is detached and
    appended on CPU; ``compute`` concatenates the complete sequence exactly
    once and then calls :func:`compute_representation_alignment_metrics`.
    """

    def __init__(self, embedding_dim: int = 512) -> None:
        if int(embedding_dim) <= 0:
            raise ValueError("embedding_dim must be positive")
        self.embedding_dim = int(embedding_dim)
        self._audio: List[torch.Tensor] = []
        self._visual: List[torch.Tensor] = []
        self._labels: List[torch.Tensor] = []

    @property
    def num_samples(self) -> int:
        return sum(int(values.size(0)) for values in self._audio)

    def update(
        self,
        audio_embeddings: torch.Tensor,
        visual_embeddings: torch.Tensor,
        labels: torch.Tensor,
    ) -> None:
        audio, visual = _validate_embedding_pair(
            audio_embeddings,
            visual_embeddings,
        )
        if audio.size(1) != self.embedding_dim:
            raise ValueError(
                "expected {}-d embeddings, got {}".format(
                    self.embedding_dim, audio.size(1)
                )
            )
        if not isinstance(labels, torch.Tensor) or labels.ndim != 1:
            raise ValueError("labels must be a [batch] tensor")
        if labels.is_floating_point() or labels.is_complex():
            raise TypeError("labels must use an integer dtype")
        if labels.size(0) != audio.size(0):
            raise ValueError("label batch size must match embedding batch size")
        self._audio.append(audio.detach().to(device="cpu", dtype=torch.float64))
        self._visual.append(visual.detach().to(device="cpu", dtype=torch.float64))
        self._labels.append(labels.detach().to(device="cpu", dtype=torch.long))

    def all_tensors(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self._audio:
            raise RuntimeError("no validation embeddings were collected")
        return (
            torch.cat(self._audio, dim=0),
            torch.cat(self._visual, dim=0),
            torch.cat(self._labels, dim=0),
        )

    def compute(self) -> Dict[str, float]:
        audio_all, visual_all, labels_all = self.all_tensors()
        return compute_representation_alignment_metrics(
            audio_all,
            visual_all,
            labels_all,
        )


@dataclass(frozen=True)
class HeadSpec:
    """Dataset-specific shared classifier specification."""

    num_classes: int
    hidden_dims: Tuple[int, ...] = ()
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.num_classes <= 0:
            raise ValueError("num_classes must be positive")
        if any(width <= 0 for width in self.hidden_dims):
            raise ValueError("all hidden dimensions must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


def _build_head(input_dim: int, spec: HeadSpec) -> nn.Module:
    dimensions = (int(input_dim),) + spec.hidden_dims + (spec.num_classes,)
    layers = []
    for index, (in_dim, out_dim) in enumerate(
        zip(dimensions[:-1], dimensions[1:])
    ):
        layers.append(nn.Linear(in_dim, out_dim, bias=True))
        if index < len(dimensions) - 2:
            layers.append(nn.ReLU())
            if spec.dropout:
                layers.append(nn.Dropout(spec.dropout))
    return nn.Sequential(*layers)


def _canonical_dataset_name(dataset: str) -> str:
    return "".join(character for character in dataset.upper() if character.isalnum())


# Add future CREMA-D-like audio/visual datasets here instead of duplicating the
# model implementation.  The tuple is (classifier specification, visual kind).
_AV_DATASET_SPECS = {
    "AVMNIST": (HeadSpec(10, (100,), 0.0), "image"),
    "CREMAD": (HeadSpec(6), "clip"),
    "KINETICSSOUNDS": (HeadSpec(31, (512,), 0.1), "clip"),
    "RAVDESS": (HeadSpec(8), "clip"),
}


def _sinusoidal_position_encoding(
    length: int,
    width: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return a parameter-free ``[1, length, width]`` position encoding."""

    if length <= 0 or width <= 0:
        raise ValueError("position-encoding length and width must be positive")
    positions = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    even_indices = torch.arange(0, width, 2, device=device, dtype=torch.float32)
    frequencies = torch.exp(-math.log(10000.0) * even_indices / float(width))
    encoding = torch.zeros(length, width, device=device, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(positions * frequencies)
    if width > 1:
        encoding[:, 1::2] = torch.cos(
            positions * frequencies[: encoding[:, 1::2].shape[1]]
        )
    return encoding.unsqueeze(0).to(dtype=dtype)


class ResidualCrossAttention(nn.Module):
    """Read source tokens while retaining the complete target representation.

    The operation is

    ``target + alpha * CrossAttention(Q=target, K=source, V=source)``.

    Its output length is therefore the target token length.  ``alpha`` is a
    learnable scalar initialized to a small value so the initial network stays
    close to the ordinary two-ResNet baseline.
    """

    def __init__(
        self,
        target_dim: int,
        source_dim: int,
        *,
        hidden_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.0,
        residual_scale_init: float = 0.1,
        add_position_encoding: bool = True,
    ) -> None:
        super().__init__()
        if target_dim <= 0 or source_dim <= 0 or hidden_dim <= 0:
            raise ValueError("attention dimensions must be positive")
        if num_heads <= 0 or hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by a positive num_heads")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.target_dim = int(target_dim)
        self.source_dim = int(source_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.add_position_encoding = bool(add_position_encoding)

        self.target_norm = nn.LayerNorm(target_dim)
        self.source_norm = nn.LayerNorm(source_dim)
        self.query_projection = nn.Linear(target_dim, hidden_dim, bias=False)
        self.source_projection = nn.Linear(source_dim, hidden_dim, bias=False)
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.output_projection = nn.Linear(hidden_dim, target_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.residual_scale = nn.Parameter(
            torch.tensor(float(residual_scale_init), dtype=torch.float32)
        )

    def forward(
        self,
        target_tokens: torch.Tensor,
        source_tokens: torch.Tensor,
        *,
        target_key_padding_mask: Optional[torch.Tensor] = None,
        source_key_padding_mask: Optional[torch.Tensor] = None,
        source_batch_permutation: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if target_tokens.ndim != 3 or target_tokens.size(-1) != self.target_dim:
            raise ValueError(
                "target tokens must have shape [B, N_target, {}], got {}".format(
                    self.target_dim, tuple(target_tokens.shape)
                )
            )
        if source_tokens.ndim != 3 or source_tokens.size(-1) != self.source_dim:
            raise ValueError(
                "source tokens must have shape [B, N_source, {}], got {}".format(
                    self.source_dim, tuple(source_tokens.shape)
                )
            )
        if target_tokens.size(0) != source_tokens.size(0):
            raise ValueError("target and source token batch sizes must match")
        if target_key_padding_mask is not None:
            if target_key_padding_mask.shape != target_tokens.shape[:2]:
                raise ValueError(
                    "target padding mask must have shape [B, N_target]"
                )
            target_key_padding_mask = target_key_padding_mask.to(
                device=target_tokens.device,
                dtype=torch.bool,
            )
        if source_key_padding_mask is not None:
            if source_key_padding_mask.shape != source_tokens.shape[:2]:
                raise ValueError(
                    "source padding mask must have shape [B, N_source]"
                )
            source_key_padding_mask = source_key_padding_mask.to(
                device=source_tokens.device,
                dtype=torch.bool,
            )
        if source_batch_permutation is not None:
            permutation = source_batch_permutation.to(
                device=source_tokens.device,
                dtype=torch.long,
            )
            batch_size = int(source_tokens.size(0))
            if permutation.ndim != 1 or permutation.numel() != batch_size:
                raise ValueError(
                    "source batch permutation must have shape [B]"
                )
            if not torch.equal(
                torch.sort(permutation).values,
                torch.arange(batch_size, device=permutation.device),
            ):
                raise ValueError(
                    "source batch permutation must contain every batch index once"
                )
            source_tokens = source_tokens.index_select(0, permutation)
            if source_key_padding_mask is not None:
                source_key_padding_mask = source_key_padding_mask.index_select(
                    0,
                    permutation,
                )

        query = self.query_projection(self.target_norm(target_tokens))
        source = self.source_projection(self.source_norm(source_tokens))
        if self.add_position_encoding:
            query = query + _sinusoidal_position_encoding(
                query.size(1),
                query.size(2),
                device=query.device,
                dtype=query.dtype,
            )
            source = source + _sinusoidal_position_encoding(
                source.size(1),
                source.size(2),
                device=source.device,
                dtype=source.dtype,
            )

        attended, _ = self.attention(
            query=query,
            key=source,
            value=source,
            key_padding_mask=source_key_padding_mask,
            need_weights=False,
        )
        delta = self.dropout(self.output_projection(attended))
        if target_key_padding_mask is not None:
            delta = delta.masked_fill(target_key_padding_mask.unsqueeze(2), 0.0)
        return target_tokens + self.residual_scale.to(delta.dtype) * delta


class AVResNetFullVersionBranch(nn.Module):
    """One target-owned split ResNet and its incoming Cross-Attention.

    The audio branch owns visual-to-audio attention.  The visual branch owns
    audio-to-visual attention.  This ownership makes a future bilevel trainer
    able to copy and optimize one complete target-side branch as ``U_i``.
    """

    output_dim = 512

    def __init__(
        self,
        modality: str,
        *,
        attention_dim: int = 128,
        attention_heads: int = 4,
        attention_dropout: float = 0.0,
        residual_scale_init: float = 0.1,
        visual_token_grid: Tuple[int, int] = (7, 7),
        add_position_encoding: bool = True,
        cross_attention_after: str = "layer2",
        visual_input_kind: str = "clip",
        tokenization_mode: str = "av_temporal_grid",
        backbone: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        if modality not in MODALITY_ORDER:
            raise ValueError("modality must be audio or visual")
        if visual_input_kind not in ("image", "clip"):
            raise ValueError("visual_input_kind must be image or clip")
        if tokenization_mode not in ("av_temporal_grid", "native_spatial"):
            raise ValueError(
                "tokenization_mode must be av_temporal_grid or native_spatial"
            )
        if (
            len(visual_token_grid) != 2
            or int(visual_token_grid[0]) <= 0
            or int(visual_token_grid[1]) <= 0
        ):
            raise ValueError("visual_token_grid must contain two positive integers")

        self.modality = modality
        self.visual_input_kind = visual_input_kind
        self.tokenization_mode = tokenization_mode
        self.cross_attention_after = _validate_cross_attention_location(
            cross_attention_after
        )
        self.attention_enabled = self.cross_attention_after != "none"
        # With attention disabled, run through layer4 before the ordinary
        # global pooling path.  This keeps the generic split implementation
        # simple without creating an unused attention module.
        self.split_stage = (
            self.cross_attention_after if self.attention_enabled else "layer4"
        )
        self.feature_channels = _RESNET_STAGE_CHANNELS[self.split_stage]
        self.visual_token_grid = (
            int(visual_token_grid[0]),
            int(visual_token_grid[1]),
        )
        backbone_modality = modality
        if modality == "visual" and visual_input_kind == "image":
            backbone_modality = "image"
        self.backbone = (
            resnet18(modality=backbone_modality)
            if backbone is None
            else backbone
        )
        required_parts = (
            "conv1",
            "bn1",
            "relu",
            "maxpool",
            "layer1",
            "layer2",
            "layer3",
            "layer4",
        )
        missing = [name for name in required_parts if not hasattr(self.backbone, name)]
        if missing:
            raise ValueError(
                "backbone is missing split-ResNet modules: {}".format(missing)
            )
        if self.attention_enabled:
            self.cross_attention: nn.Module = ResidualCrossAttention(
                target_dim=self.feature_channels,
                source_dim=self.feature_channels,
                hidden_dim=attention_dim,
                num_heads=attention_heads,
                dropout=attention_dropout,
                residual_scale_init=residual_scale_init,
                add_position_encoding=add_position_encoding,
            )
        else:
            self.cross_attention = nn.Identity()

    def encode_early(
        self,
        inputs: torch.Tensor,
    ) -> Tuple[torch.Tensor, int, int]:
        """Run the stem and residual stages through the configured split.

        Returns ``(feature_map, batch_size, frame_count)``.  Visual frames are
        temporarily flattened into the feature-map batch dimension.
        """

        if self.modality == "audio":
            if inputs.ndim != 4 or inputs.size(1) != 1:
                raise ValueError("audio input must have shape [B, 1, H, W]")
            batch_size = int(inputs.size(0))
            frame_count = 1
            values = inputs
        elif self.visual_input_kind == "image":
            if inputs.ndim != 4 or inputs.size(1) != 1:
                raise ValueError(
                    "visual image input must have shape [B, 1, H, W]"
                )
            batch_size = int(inputs.size(0))
            frame_count = 1
            values = inputs
        else:
            if inputs.ndim == 4:
                if inputs.size(1) != 3:
                    raise ValueError("visual image input must have shape [B, 3, H, W]")
                batch_size = int(inputs.size(0))
                frame_count = 1
                values = inputs
            elif inputs.ndim == 5:
                if inputs.size(1) != 3:
                    raise ValueError(
                        "visual clip input must have shape [B, 3, T, H, W]"
                    )
                batch_size = int(inputs.size(0))
                frame_count = int(inputs.size(2))
                if frame_count <= 0:
                    raise ValueError("visual clips must contain at least one frame")
                values = inputs.permute(0, 2, 1, 3, 4).contiguous().reshape(
                    batch_size * frame_count,
                    inputs.size(1),
                    inputs.size(3),
                    inputs.size(4),
                )
            else:
                raise ValueError(
                    "visual input must have shape [B, 3, H, W] or [B, 3, T, H, W]"
                )

        values = self.backbone.conv1(values)
        values = self.backbone.bn1(values)
        values = self.backbone.relu(values)
        values = self.backbone.maxpool(values)
        for stage in _RESNET_STAGES:
            values = getattr(self.backbone, stage)(values)
            if stage == self.split_stage:
                break
        if values.ndim != 4 or values.size(1) != self.feature_channels:
            raise ValueError(
                "{} must return [B*, {}, H, W], got {}".format(
                    self.split_stage,
                    self.feature_channels,
                    tuple(values.shape),
                )
            )
        return values, batch_size, frame_count

    def tokenize(
        self,
        feature_map: torch.Tensor,
        batch_size: int,
        frame_count: int,
    ) -> torch.Tensor:
        """Convert the configured intermediate map into attention tokens."""

        if not self.attention_enabled:
            raise RuntimeError("tokenize is unavailable when cross-attention is disabled")
        if feature_map.ndim != 4 or feature_map.size(1) != self.feature_channels:
            raise ValueError(
                "feature_map must have shape [B*, {}, H, W]".format(
                    self.feature_channels
                )
            )
        if self.tokenization_mode == "native_spatial":
            if feature_map.size(0) != batch_size or frame_count != 1:
                raise ValueError("native spatial feature-map layout is inconsistent")
            return feature_map.flatten(2).transpose(1, 2).contiguous()
        if self.modality == "audio":
            if feature_map.size(0) != batch_size or frame_count != 1:
                raise ValueError("audio feature-map layout is inconsistent")
            # Spectrogram H is frequency and W is time.
            return feature_map.mean(dim=2).transpose(1, 2).contiguous()

        if feature_map.size(0) != batch_size * frame_count:
            raise ValueError("visual feature-map layout is inconsistent")
        grid_h, grid_w = self.visual_token_grid
        pooled = F.adaptive_avg_pool2d(feature_map, (grid_h, grid_w))
        return (
            pooled.reshape(
                batch_size,
                frame_count,
                self.feature_channels,
                grid_h,
                grid_w,
            )
            .permute(0, 1, 3, 4, 2)
            .contiguous()
            .reshape(
                batch_size,
                frame_count * grid_h * grid_w,
                self.feature_channels,
            )
        )

    def inject_enhanced_tokens(
        self,
        feature_map: torch.Tensor,
        original_tokens: torch.Tensor,
        enhanced_tokens: torch.Tensor,
        batch_size: int,
        frame_count: int,
    ) -> torch.Tensor:
        """Inject only the attention correction into the original feature map."""

        if not self.attention_enabled:
            raise RuntimeError(
                "attention injection is unavailable when cross-attention is disabled"
            )
        if original_tokens.shape != enhanced_tokens.shape:
            raise ValueError("original and enhanced token shapes must match")
        delta = enhanced_tokens - original_tokens
        if self.tokenization_mode == "native_spatial":
            height, width = feature_map.shape[-2:]
            if (
                feature_map.size(0) != batch_size
                or frame_count != 1
                or delta.size(1) != height * width
            ):
                raise ValueError("native spatial token count does not match feature map")
            return feature_map + delta.transpose(1, 2).reshape(
                batch_size,
                self.feature_channels,
                height,
                width,
            )
        if self.modality == "audio":
            if delta.size(1) != feature_map.size(3):
                raise ValueError("audio token count must equal feature-map time width")
            return feature_map + delta.transpose(1, 2).unsqueeze(2)

        grid_h, grid_w = self.visual_token_grid
        if delta.size(1) != frame_count * grid_h * grid_w:
            raise ValueError("visual token count does not match frame/grid layout")
        delta_maps = (
            delta.reshape(
                batch_size,
                frame_count,
                grid_h,
                grid_w,
                self.feature_channels,
            )
            .permute(0, 1, 4, 2, 3)
            .contiguous()
            .reshape(
                batch_size * frame_count,
                self.feature_channels,
                grid_h,
                grid_w,
            )
        )
        # The paper reproduction environment's CUDA kernel does not implement
        # bilinear interpolation for bfloat16.  Keep this parameter-free resize
        # in fp32, then restore the feature-map dtype for the residual add.
        delta_maps = F.interpolate(
            delta_maps.float(),
            size=feature_map.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).to(dtype=feature_map.dtype)
        return feature_map + delta_maps

    def encode_late(
        self,
        feature_map: torch.Tensor,
        batch_size: int,
        frame_count: int,
    ) -> torch.Tensor:
        """Run the residual stages after the split, then pool the clip."""

        values = feature_map
        split_index = _RESNET_STAGES.index(self.split_stage)
        for stage in _RESNET_STAGES[split_index + 1 :]:
            values = getattr(self.backbone, stage)(values)
        values = torch.flatten(F.adaptive_avg_pool2d(values, 1), 1)
        if self.modality == "audio":
            if values.size(0) != batch_size:
                raise ValueError("audio late feature batch size is inconsistent")
            return values
        if values.size(0) != batch_size * frame_count:
            raise ValueError("visual late feature batch size is inconsistent")
        return values.reshape(batch_size, frame_count, self.output_dim).mean(dim=1)


class AVResNetFullVersionModel(nn.Module):
    """Audio/visual two-ResNet model with real cross-modal interaction.

    ``branch_overrides`` exists for a future bilevel engine.  Replacing the
    audio branch with ``U_audio``, for example, still executes the real visual
    branch and both Cross-Attention directions.  Freezing the non-target branch
    is an optimizer/trainer responsibility, not a forward-pass side effect.
    """

    feature_dim = 512

    def __init__(
        self,
        head_spec: HeadSpec,
        visual_input_kind: str = "clip",
        *,
        attention_dim: int = 128,
        attention_heads: int = 4,
        attention_dropout: float = 0.0,
        residual_scale_init: float = 0.1,
        visual_token_grid: Tuple[int, int] = (7, 7),
        add_position_encoding: bool = True,
        cross_attention_after: str = "layer2",
        branches: Optional[Mapping[str, nn.Module]] = None,
        dataset: str = "custom",
    ) -> None:
        super().__init__()
        if visual_input_kind not in ("image", "clip"):
            raise ValueError("visual_input_kind must be image or clip")
        self.cross_attention_after = _validate_cross_attention_location(
            cross_attention_after
        )
        self.cross_attention_enabled = self.cross_attention_after != "none"
        if branches is None:
            tokenization_mode = (
                "native_spatial"
                if visual_input_kind == "image"
                else "av_temporal_grid"
            )
            branches = {
                modality: AVResNetFullVersionBranch(
                    modality,
                    attention_dim=attention_dim,
                    attention_heads=attention_heads,
                    attention_dropout=attention_dropout,
                    residual_scale_init=residual_scale_init,
                    visual_token_grid=visual_token_grid,
                    add_position_encoding=add_position_encoding,
                    cross_attention_after=self.cross_attention_after,
                    visual_input_kind=visual_input_kind,
                    tokenization_mode=tokenization_mode,
                )
                for modality in MODALITY_ORDER
            }
        if set(branches) != set(MODALITY_ORDER):
            raise ValueError("branches must contain exactly audio and visual")

        self.dataset = dataset
        self.visual_input_kind = visual_input_kind
        self.head_spec = head_spec
        self.modality_names = MODALITY_ORDER
        self.feature_dims = OrderedDict(
            (("audio", self.feature_dim), ("visual", self.feature_dim))
        )
        self.has_learnable_masks = False
        self.branches = nn.ModuleDict(
            OrderedDict((name, branches[name]) for name in MODALITY_ORDER)
        )
        for name, branch in self.branches.items():
            if int(getattr(branch, "output_dim", -1)) != self.feature_dim:
                raise ValueError("{} branch must output 512 features".format(name))
            if (
                getattr(branch, "cross_attention_after", None)
                != self.cross_attention_after
            ):
                raise ValueError(
                    "{} branch cross-attention location does not match model".format(
                        name
                    )
                )
        self.head = _build_head(2 * self.feature_dim, head_spec)

    @classmethod
    def for_dataset(
        cls,
        dataset: str,
        *,
        branches: Optional[Mapping[str, nn.Module]] = None,
        head_spec: Optional[HeadSpec] = None,
        attention_dim: int = 128,
        attention_heads: int = 4,
        attention_dropout: float = 0.0,
        residual_scale_init: float = 0.1,
        visual_token_grid: Tuple[int, int] = (7, 7),
        add_position_encoding: bool = True,
        cross_attention_after: str = "layer2",
    ) -> "AVResNetFullVersionModel":
        key = _canonical_dataset_name(dataset)
        if key not in _AV_DATASET_SPECS:
            raise KeyError("unsupported full-version A/V dataset {!r}".format(dataset))
        canonical_head, visual_kind = _AV_DATASET_SPECS[key]
        return cls(
            head_spec=canonical_head if head_spec is None else head_spec,
            visual_input_kind=visual_kind,
            attention_dim=attention_dim,
            attention_heads=attention_heads,
            attention_dropout=attention_dropout,
            residual_scale_init=residual_scale_init,
            visual_token_grid=visual_token_grid,
            add_position_encoding=add_position_encoding,
            cross_attention_after=cross_attention_after,
            branches=branches,
            dataset=key,
        )

    def forward_features(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        branch_overrides: Optional[Mapping[str, nn.Module]] = None,
        cross_attention_overrides: Optional[Mapping[str, nn.Module]] = None,
        cross_attention_source_permutations: Optional[
            Mapping[str, torch.Tensor]
        ] = None,
    ) -> "OrderedDict[str, torch.Tensor]":
        """Encode both real modalities with optional target-branch substitution."""

        if set(inputs) != set(MODALITY_ORDER):
            raise ValueError(
                "inputs must contain exactly {}; got {}".format(
                    MODALITY_ORDER, tuple(inputs.keys())
                )
            )
        branch_overrides = {} if branch_overrides is None else branch_overrides
        unknown = set(branch_overrides) - set(MODALITY_ORDER)
        if unknown:
            raise ValueError("unknown branch overrides: {}".format(sorted(unknown)))
        attention_overrides = (
            {} if cross_attention_overrides is None else cross_attention_overrides
        )
        unknown_attention_overrides = set(attention_overrides) - set(
            MODALITY_ORDER
        )
        if unknown_attention_overrides:
            raise ValueError(
                "unknown cross-attention override targets: {}".format(
                    sorted(unknown_attention_overrides)
                )
            )
        source_permutations = (
            {}
            if cross_attention_source_permutations is None
            else cross_attention_source_permutations
        )
        unknown_permutations = set(source_permutations) - set(MODALITY_ORDER)
        if unknown_permutations:
            raise ValueError(
                "unknown cross-attention permutation targets: {}".format(
                    sorted(unknown_permutations)
                )
            )

        audio_branch = branch_overrides.get("audio", self.branches["audio"])
        visual_branch = branch_overrides.get("visual", self.branches["visual"])
        audio_map, audio_batch, audio_frames = audio_branch.encode_early(
            inputs["audio"]
        )
        visual_map, visual_batch, visual_frames = visual_branch.encode_early(
            inputs["visual"]
        )
        if audio_batch != visual_batch:
            raise ValueError("audio and visual input batch sizes must match")
        if self.visual_input_kind == "clip" and inputs["visual"].ndim != 5:
            raise ValueError("this dataset expects visual input [B, 3, T, H, W]")
        if self.visual_input_kind == "image" and inputs["visual"].ndim != 4:
            raise ValueError("this dataset expects visual input [B, 1, H, W]")

        for modality, branch in (
            ("audio", audio_branch),
            ("visual", visual_branch),
        ):
            if (
                getattr(branch, "cross_attention_after", None)
                != self.cross_attention_after
            ):
                raise ValueError(
                    "{} branch override has a different attention location".format(
                        modality
                    )
                )

        if not self.cross_attention_enabled:
            if attention_overrides:
                raise ValueError(
                    "cross-attention overrides require cross-attention to be enabled"
                )
            return OrderedDict(
                (
                    (
                        "audio",
                        audio_branch.encode_late(
                            audio_map,
                            audio_batch,
                            audio_frames,
                        ),
                    ),
                    (
                        "visual",
                        visual_branch.encode_late(
                            visual_map,
                            visual_batch,
                            visual_frames,
                        ),
                    ),
                )
            )

        audio_tokens = audio_branch.tokenize(audio_map, audio_batch, audio_frames)
        visual_tokens = visual_branch.tokenize(
            visual_map, visual_batch, visual_frames
        )

        # Both directions read the same pre-attention features.  The incoming
        # attention module is owned by its target branch.
        audio_attention = attention_overrides.get(
            "audio",
            audio_branch.cross_attention,
        )
        visual_attention = attention_overrides.get(
            "visual",
            visual_branch.cross_attention,
        )
        enhanced_audio = audio_attention(
            audio_tokens,
            visual_tokens,
            source_batch_permutation=source_permutations.get("audio"),
        )
        enhanced_visual = visual_attention(
            visual_tokens,
            audio_tokens,
            source_batch_permutation=source_permutations.get("visual"),
        )
        audio_map = audio_branch.inject_enhanced_tokens(
            audio_map,
            audio_tokens,
            enhanced_audio,
            audio_batch,
            audio_frames,
        )
        visual_map = visual_branch.inject_enhanced_tokens(
            visual_map,
            visual_tokens,
            enhanced_visual,
            visual_batch,
            visual_frames,
        )

        return OrderedDict(
            (
                (
                    "audio",
                    audio_branch.encode_late(audio_map, audio_batch, audio_frames),
                ),
                (
                    "visual",
                    visual_branch.encode_late(
                        visual_map, visual_batch, visual_frames
                    ),
                ),
            )
        )

    def fuse_encoded(self, encoded: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Classify already cross-attended 512-d audio and visual features."""

        if set(encoded) != set(MODALITY_ORDER):
            raise ValueError("encoded must contain exactly audio and visual")
        ordered = []
        batch_size = None
        for modality in MODALITY_ORDER:
            feature = encoded[modality]
            if feature.ndim != 2 or feature.size(1) != self.feature_dim:
                raise ValueError(
                    "{} feature must have shape [B, 512], got {}".format(
                        modality, tuple(feature.shape)
                    )
                )
            if batch_size is None:
                batch_size = feature.size(0)
            elif feature.size(0) != batch_size:
                raise ValueError("encoded feature batch sizes do not match")
            ordered.append(feature)
        return self.head(torch.cat(ordered, dim=1))

    def forward_fused(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        branch_overrides: Optional[Mapping[str, nn.Module]] = None,
        cross_attention_overrides: Optional[Mapping[str, nn.Module]] = None,
    ) -> torch.Tensor:
        return self.fuse_encoded(
            self.forward_features(
                inputs,
                branch_overrides=branch_overrides,
                cross_attention_overrides=cross_attention_overrides,
            )
        )

    def forward(
        self,
        inputs: Mapping[str, torch.Tensor],
        *,
        branch_overrides: Optional[Mapping[str, nn.Module]] = None,
        cross_attention_overrides: Optional[Mapping[str, nn.Module]] = None,
    ) -> torch.Tensor:
        return self.forward_fused(
            inputs,
            branch_overrides=branch_overrides,
            cross_attention_overrides=cross_attention_overrides,
        )

    def theta_parameters(self) -> Iterable[nn.Parameter]:
        """ResNet and target-owned Cross-Attention parameters."""

        return self.branches.parameters()

    def shared_parameters(self) -> Iterable[nn.Parameter]:
        """Final shared concat classifier parameters."""

        return self.head.parameters()

    def cross_attention_parameters(self) -> Iterable[nn.Parameter]:
        if not self.cross_attention_enabled:
            return
        for branch in self.branches.values():
            yield from branch.cross_attention.parameters()

    def core_parameters(self) -> Iterable[nn.Parameter]:
        yield from self.theta_parameters()
        yield from self.shared_parameters()

    def core_state_dict(self) -> "OrderedDict[str, torch.Tensor]":
        return OrderedDict(self.state_dict().items())

    def core_signature(self) -> Tuple[Tuple[str, Tuple[int, ...]], ...]:
        return tuple(
            (key, tuple(value.shape))
            for key, value in self.core_state_dict().items()
        )

    def head_linear_shapes(self) -> Tuple[Tuple[int, int], ...]:
        return tuple(
            (module.in_features, module.out_features)
            for module in self.head.modules()
            if isinstance(module, nn.Linear)
        )

    def new_validation_embedding_accumulator(
        self,
    ) -> ValidationEmbeddingAccumulator:
        """Create the full-set alignment collector for one validation epoch."""

        return ValidationEmbeddingAccumulator(embedding_dim=self.feature_dim)

    def representation_alignment_metrics(
        self,
        audio_all: torch.Tensor,
        visual_all: torch.Tensor,
        labels_all: torch.Tensor,
    ) -> Dict[str, float]:
        """Compute diagnostics for this model's final 512-d embeddings."""

        if audio_all.ndim != 2 or audio_all.size(1) != self.feature_dim:
            raise ValueError("audio_all must have shape [N, 512]")
        if visual_all.ndim != 2 or visual_all.size(1) != self.feature_dim:
            raise ValueError("visual_all must have shape [N, 512]")
        return compute_representation_alignment_metrics(
            audio_all,
            visual_all,
            labels_all,
        )


def _validate_sequence_cross_attention_location(value: str) -> str:
    location = str(value).lower()
    if location not in SEQUENCE_CROSS_ATTENTION_LOCATIONS:
        raise ValueError(
            "cross_attention_after must be one of {}; got {!r}".format(
                SEQUENCE_CROSS_ATTENTION_LOCATIONS,
                value,
            )
        )
    return location


class SequenceTransformerFullVersionBranch(nn.Module):
    """One CMU-MOSI modality encoder and its incoming Cross-Attention.

    The encoder retains the Simplify model's 1x1 input projection and H8/L4
    Transformer.  ``encode_early`` runs through the selected block and returns
    batch-first sequence tokens; ``encode_late`` runs the remaining blocks and
    performs the same padding-aware mean pooling as the Simplify encoder.
    """

    output_dim = 768
    num_layers = 4

    def __init__(
        self,
        modality: str,
        input_dim: int,
        *,
        d_model: int = 768,
        nhead: int = 8,
        transformer_dropout: float = 0.1,
        attention_dim: int = 128,
        attention_heads: int = 4,
        attention_dropout: float = 0.0,
        residual_scale_init: float = 0.1,
        add_position_encoding: bool = True,
        cross_attention_after: str = "block2",
    ) -> None:
        super().__init__()
        if modality not in SEQUENCE_MODALITY_ORDER:
            raise ValueError("CMU-MOSI modality must be text or audio")
        if int(input_dim) <= 0:
            raise ValueError("input_dim must be positive")
        if int(d_model) != self.output_dim:
            raise ValueError("CMU-MOSI full version is fixed to d_model=768")
        if int(nhead) != 8 or int(d_model) % int(nhead):
            raise ValueError("CMU-MOSI full version is fixed to H=8")

        self.modality = str(modality)
        self.input_dim = int(input_dim)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.cross_attention_after = _validate_sequence_cross_attention_location(
            cross_attention_after
        )
        self.attention_enabled = self.cross_attention_after != "none"
        self.split_index = (
            self.num_layers - 1
            if not self.attention_enabled
            else int(self.cross_attention_after.removeprefix("block")) - 1
        )

        self.input_projection = nn.Conv1d(
            self.input_dim,
            self.d_model,
            kernel_size=1,
            bias=False,
        )
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=4 * self.d_model,
            dropout=float(transformer_dropout),
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=self.num_layers,
        )
        if self.attention_enabled:
            self.cross_attention: nn.Module = ResidualCrossAttention(
                target_dim=self.d_model,
                source_dim=self.d_model,
                hidden_dim=attention_dim,
                num_heads=attention_heads,
                dropout=attention_dropout,
                residual_scale_init=residual_scale_init,
                add_position_encoding=add_position_encoding,
            )
        else:
            self.cross_attention = nn.Identity()

    def _padding_mask(
        self,
        values: torch.Tensor,
        lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if values.ndim != 3 or values.size(2) != self.input_dim:
            raise ValueError(
                "{} input must have shape [B, L, {}], got {}".format(
                    self.modality,
                    self.input_dim,
                    tuple(values.shape),
                )
            )
        if lengths is None or lengths.ndim != 1 or lengths.size(0) != values.size(0):
            raise ValueError("lengths must have shape [B]")
        lengths = lengths.to(device=values.device, dtype=torch.long)
        sequence_length = int(values.size(1))
        if bool(torch.any(lengths < 1).item()) or bool(
            torch.any(lengths > sequence_length).item()
        ):
            raise ValueError(
                "every sequence length must satisfy 1 <= length <= padded length"
            )
        positions = torch.arange(sequence_length, device=values.device).unsqueeze(0)
        return positions >= lengths.unsqueeze(1), lengths

    def encode_early(
        self,
        values: torch.Tensor,
        lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        padding_mask, lengths = self._padding_mask(values, lengths)
        encoded = self.input_projection(values.transpose(1, 2)).permute(2, 0, 1)
        for index in range(self.split_index + 1):
            encoded = self.transformer.layers[index](
                encoded,
                src_key_padding_mask=padding_mask,
            )
        return encoded.permute(1, 0, 2), padding_mask, lengths

    def encode_late(
        self,
        tokens: torch.Tensor,
        padding_mask: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        if tokens.ndim != 3 or tokens.size(2) != self.d_model:
            raise ValueError("tokens must have shape [B, L, 768]")
        if padding_mask.shape != tokens.shape[:2]:
            raise ValueError("padding mask must have shape [B, L]")
        encoded = tokens.permute(1, 0, 2)
        for index in range(self.split_index + 1, self.num_layers):
            encoded = self.transformer.layers[index](
                encoded,
                src_key_padding_mask=padding_mask,
            )
        encoded = encoded.permute(1, 0, 2)
        valid = (~padding_mask).unsqueeze(2).to(dtype=encoded.dtype)
        return (encoded * valid).sum(dim=1) / lengths.unsqueeze(1).to(
            dtype=encoded.dtype
        )


_SEQUENCE_FULL_DATASET_SPECS = {
    "CMUMOSI": (
        OrderedDict((("text", 300), ("audio", 74))),
        HeadSpec(2, (512,), 0.1),
    ),
}


class SequenceTransformerFullVersionModel(nn.Module):
    """Paired text/audio H8/L4 Transformer with bidirectional attention."""

    feature_dim = 768

    def __init__(
        self,
        input_dims: Mapping[str, int],
        head_spec: HeadSpec,
        *,
        transformer_dropout: float = 0.1,
        attention_dim: int = 128,
        attention_heads: int = 4,
        attention_dropout: float = 0.0,
        residual_scale_init: float = 0.1,
        add_position_encoding: bool = True,
        cross_attention_after: str = "block2",
        branches: Optional[Mapping[str, nn.Module]] = None,
        dataset: str = "custom",
    ) -> None:
        super().__init__()
        ordered_dims = OrderedDict(
            (name, int(width)) for name, width in input_dims.items()
        )
        if tuple(ordered_dims) != SEQUENCE_MODALITY_ORDER:
            raise ValueError("sequence full version requires text, audio modality order")
        self.cross_attention_after = _validate_sequence_cross_attention_location(
            cross_attention_after
        )
        self.cross_attention_enabled = self.cross_attention_after != "none"
        if branches is None:
            branches = OrderedDict(
                (
                    modality,
                    SequenceTransformerFullVersionBranch(
                        modality,
                        ordered_dims[modality],
                        transformer_dropout=transformer_dropout,
                        attention_dim=attention_dim,
                        attention_heads=attention_heads,
                        attention_dropout=attention_dropout,
                        residual_scale_init=residual_scale_init,
                        add_position_encoding=add_position_encoding,
                        cross_attention_after=self.cross_attention_after,
                    ),
                )
                for modality in SEQUENCE_MODALITY_ORDER
            )
        if set(branches) != set(SEQUENCE_MODALITY_ORDER):
            raise ValueError("branches must contain exactly text and audio")

        self.dataset = str(dataset)
        self.input_dims = ordered_dims
        self.head_spec = head_spec
        self.modality_names = SEQUENCE_MODALITY_ORDER
        self.feature_dims = OrderedDict(
            (modality, self.feature_dim) for modality in self.modality_names
        )
        self.has_learnable_masks = False
        self.branches = nn.ModuleDict(
            OrderedDict(
                (modality, branches[modality]) for modality in self.modality_names
            )
        )
        for modality, branch in self.branches.items():
            if int(getattr(branch, "output_dim", -1)) != self.feature_dim:
                raise ValueError("{} branch must output 768 features".format(modality))
            if (
                getattr(branch, "cross_attention_after", None)
                != self.cross_attention_after
            ):
                raise ValueError(
                    "{} branch cross-attention location does not match model".format(
                        modality
                    )
                )
        self.head = _build_head(2 * self.feature_dim, head_spec)

    @classmethod
    def for_dataset(
        cls,
        dataset: str,
        *,
        branches: Optional[Mapping[str, nn.Module]] = None,
        head_spec: Optional[HeadSpec] = None,
        transformer_dropout: float = 0.1,
        attention_dim: int = 128,
        attention_heads: int = 4,
        attention_dropout: float = 0.0,
        residual_scale_init: float = 0.1,
        add_position_encoding: bool = True,
        cross_attention_after: str = "block2",
    ) -> "SequenceTransformerFullVersionModel":
        key = _canonical_dataset_name(dataset)
        if key not in _SEQUENCE_FULL_DATASET_SPECS:
            raise KeyError(
                "unsupported full-version sequence dataset {!r}".format(dataset)
            )
        input_dims, canonical_head = _SEQUENCE_FULL_DATASET_SPECS[key]
        return cls(
            input_dims=input_dims,
            head_spec=canonical_head if head_spec is None else head_spec,
            transformer_dropout=transformer_dropout,
            attention_dim=attention_dim,
            attention_heads=attention_heads,
            attention_dropout=attention_dropout,
            residual_scale_init=residual_scale_init,
            add_position_encoding=add_position_encoding,
            cross_attention_after=cross_attention_after,
            branches=branches,
            dataset=key,
        )

    def forward_features(
        self,
        inputs: Mapping[str, torch.Tensor],
        lengths: Mapping[str, torch.Tensor],
        *,
        branch_overrides: Optional[Mapping[str, nn.Module]] = None,
        cross_attention_overrides: Optional[Mapping[str, nn.Module]] = None,
        cross_attention_source_permutations: Optional[
            Mapping[str, torch.Tensor]
        ] = None,
    ) -> "OrderedDict[str, torch.Tensor]":
        if set(inputs) != set(self.modality_names):
            raise ValueError("inputs must contain exactly text and audio")
        if set(lengths) != set(self.modality_names):
            raise ValueError("lengths must contain exactly text and audio")
        branch_overrides = {} if branch_overrides is None else branch_overrides
        unknown = set(branch_overrides) - set(self.modality_names)
        if unknown:
            raise ValueError("unknown branch overrides: {}".format(sorted(unknown)))
        attention_overrides = (
            {} if cross_attention_overrides is None else cross_attention_overrides
        )
        unknown_attention_overrides = set(attention_overrides) - set(
            self.modality_names
        )
        if unknown_attention_overrides:
            raise ValueError(
                "unknown cross-attention override targets: {}".format(
                    sorted(unknown_attention_overrides)
                )
            )
        source_permutations = (
            {}
            if cross_attention_source_permutations is None
            else cross_attention_source_permutations
        )
        unknown_permutations = set(source_permutations) - set(
            self.modality_names
        )
        if unknown_permutations:
            raise ValueError(
                "unknown cross-attention permutation targets: {}".format(
                    sorted(unknown_permutations)
                )
            )
        branches = {
            modality: branch_overrides.get(modality, self.branches[modality])
            for modality in self.modality_names
        }
        for modality, branch in branches.items():
            if (
                getattr(branch, "cross_attention_after", None)
                != self.cross_attention_after
            ):
                raise ValueError(
                    "{} branch override has a different attention location".format(
                        modality
                    )
                )

        early = {
            modality: branches[modality].encode_early(
                inputs[modality],
                lengths[modality],
            )
            for modality in self.modality_names
        }
        text_tokens, text_mask, text_lengths = early["text"]
        audio_tokens, audio_mask, audio_lengths = early["audio"]
        if text_tokens.size(0) != audio_tokens.size(0):
            raise ValueError("text and audio batch sizes must match")

        if self.cross_attention_enabled:
            original_text = text_tokens
            original_audio = audio_tokens
            text_attention = attention_overrides.get(
                "text",
                branches["text"].cross_attention,
            )
            audio_attention = attention_overrides.get(
                "audio",
                branches["audio"].cross_attention,
            )
            text_tokens = text_attention(
                original_text,
                original_audio,
                target_key_padding_mask=text_mask,
                source_key_padding_mask=audio_mask,
                source_batch_permutation=source_permutations.get("text"),
            )
            audio_tokens = audio_attention(
                original_audio,
                original_text,
                target_key_padding_mask=audio_mask,
                source_key_padding_mask=text_mask,
                source_batch_permutation=source_permutations.get("audio"),
            )
        elif attention_overrides:
            raise ValueError(
                "cross-attention overrides require cross-attention to be enabled"
            )

        return OrderedDict(
            (
                (
                    "text",
                    branches["text"].encode_late(
                        text_tokens,
                        text_mask,
                        text_lengths,
                    ),
                ),
                (
                    "audio",
                    branches["audio"].encode_late(
                        audio_tokens,
                        audio_mask,
                        audio_lengths,
                    ),
                ),
            )
        )

    def fuse_encoded(self, encoded: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if set(encoded) != set(self.modality_names):
            raise ValueError("encoded must contain exactly text and audio")
        features = []
        batch_size = None
        for modality in self.modality_names:
            feature = encoded[modality]
            if feature.ndim != 2 or feature.size(1) != self.feature_dim:
                raise ValueError(
                    "{} feature must have shape [B, 768]".format(modality)
                )
            if batch_size is None:
                batch_size = feature.size(0)
            elif feature.size(0) != batch_size:
                raise ValueError("encoded feature batch sizes do not match")
            features.append(feature)
        return self.head(torch.cat(features, dim=1))

    def forward_fused(
        self,
        inputs: Mapping[str, torch.Tensor],
        lengths: Mapping[str, torch.Tensor],
        *,
        branch_overrides: Optional[Mapping[str, nn.Module]] = None,
        cross_attention_overrides: Optional[Mapping[str, nn.Module]] = None,
    ) -> torch.Tensor:
        return self.fuse_encoded(
            self.forward_features(
                inputs,
                lengths,
                branch_overrides=branch_overrides,
                cross_attention_overrides=cross_attention_overrides,
            )
        )

    def forward(
        self,
        inputs: Mapping[str, torch.Tensor],
        lengths: Mapping[str, torch.Tensor],
        *,
        branch_overrides: Optional[Mapping[str, nn.Module]] = None,
        cross_attention_overrides: Optional[Mapping[str, nn.Module]] = None,
    ) -> torch.Tensor:
        return self.forward_fused(
            inputs,
            lengths,
            branch_overrides=branch_overrides,
            cross_attention_overrides=cross_attention_overrides,
        )

    def theta_parameters(self) -> Iterable[nn.Parameter]:
        return self.branches.parameters()

    def shared_parameters(self) -> Iterable[nn.Parameter]:
        return self.head.parameters()

    def cross_attention_parameters(self) -> Iterable[nn.Parameter]:
        if not self.cross_attention_enabled:
            return
        for branch in self.branches.values():
            yield from branch.cross_attention.parameters()

    def core_parameters(self) -> Iterable[nn.Parameter]:
        yield from self.theta_parameters()
        yield from self.shared_parameters()

    def core_state_dict(self) -> "OrderedDict[str, torch.Tensor]":
        return OrderedDict(self.state_dict().items())

    def core_signature(self) -> Tuple[Tuple[str, Tuple[int, ...]], ...]:
        return tuple(
            (key, tuple(value.shape))
            for key, value in self.core_state_dict().items()
        )

    def head_linear_shapes(self) -> Tuple[Tuple[int, int], ...]:
        return tuple(
            (module.in_features, module.out_features)
            for module in self.head.modules()
            if isinstance(module, nn.Linear)
        )

    def new_validation_embedding_accumulator(
        self,
    ) -> ValidationEmbeddingAccumulator:
        return ValidationEmbeddingAccumulator(embedding_dim=self.feature_dim)

    def representation_alignment_metrics(
        self,
        text_all: torch.Tensor,
        audio_all: torch.Tensor,
        labels_all: torch.Tensor,
    ) -> Dict[str, float]:
        return compute_representation_alignment_metrics(
            text_all,
            audio_all,
            labels_all,
        )


__all__ = [
    "AVResNetFullVersionBranch",
    "AVResNetFullVersionModel",
    "CROSS_ATTENTION_LOCATIONS",
    "HeadSpec",
    "MODALITY_ORDER",
    "ResidualCrossAttention",
    "SEQUENCE_CROSS_ATTENTION_LOCATIONS",
    "SEQUENCE_MODALITY_ORDER",
    "SequenceTransformerFullVersionBranch",
    "SequenceTransformerFullVersionModel",
    "ValidationEmbeddingAccumulator",
    "compute_representation_alignment_metrics",
    "linear_cka",
]
