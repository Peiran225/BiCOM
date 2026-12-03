"""Canonical models for the paper-first simplified-mask protocol.

The important API boundary in this module is encoded features.  A masked
forward receives exactly one raw modality and never receives (and therefore
cannot accidentally encode) the missing raw modalities.  Missing feature
slots are supplied by learnable mask parameters owned by the outer problem.

Normal and BiLevel runs should instantiate the same class with
``create_masks=False`` and ``create_masks=True``, respectively.  The
``core_state_dict`` helper deliberately excludes the BiLevel-only masks so the
two runs' common architecture can be compared directly.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.utils.resnet import resnet18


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
    dims = (input_dim,) + spec.hidden_dims + (spec.num_classes,)
    layers = []
    for index, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(nn.Linear(in_dim, out_dim, bias=True))
        if index < len(dims) - 2:
            layers.append(nn.ReLU())
            if spec.dropout:
                layers.append(nn.Dropout(spec.dropout))
    return nn.Sequential(*layers)


class CanonicalSimplifiedMaskModel(nn.Module):
    """Base class exposing fused and target-only encoded-feature forwards.

    Subclasses implement :meth:`_encode_with`.  The public
    :meth:`forward_masked` method accepts only the target modality tensor and
    its target-side length metadata.  No placeholder raw inputs are accepted.
    """

    def __init__(
        self,
        modality_names: Sequence[str],
        feature_dims: Mapping[str, int],
        encoders: Mapping[str, nn.Module],
        head: nn.Module,
        create_masks: bool,
    ) -> None:
        super().__init__()
        names = tuple(modality_names)
        if len(names) not in (2, 3):
            raise ValueError("simplified-mask models support exactly 2 or 3 modalities")
        if len(set(names)) != len(names):
            raise ValueError("modality names must be unique")
        if set(names) != set(feature_dims) or set(names) != set(encoders):
            raise ValueError("modalities, feature_dims, and encoders must have identical keys")
        if any("." in name for name in names):
            raise ValueError("modality names cannot contain '.' (PyTorch module restriction)")

        self.modality_names = names
        self.feature_dims = OrderedDict((name, int(feature_dims[name])) for name in names)
        if any(dim <= 0 for dim in self.feature_dims.values()):
            raise ValueError("feature dimensions must be positive")
        self.encoders = nn.ModuleDict(OrderedDict((name, encoders[name]) for name in names))
        self.head = head
        self.has_learnable_masks = bool(create_masks)
        if create_masks:
            self.mask_tokens = nn.ParameterDict(
                OrderedDict((name, nn.Parameter(torch.zeros(self.feature_dims[name]))) for name in names)
            )

    @property
    def mask_a(self) -> nn.Parameter:
        return self._named_mask("audio")

    @property
    def mask_v(self) -> nn.Parameter:
        return self._named_mask("visual")

    @property
    def mask_t(self) -> nn.Parameter:
        return self._named_mask("text")

    def _named_mask(self, name: str) -> nn.Parameter:
        if not self.has_learnable_masks or name not in self.modality_names:
            raise AttributeError("model has no learnable {!r} mask".format(name))
        return self.mask_tokens[name]

    def _encode_with(
        self,
        modality: str,
        encoder: nn.Module,
        inputs: torch.Tensor,
        lengths: Optional[torch.Tensor],
    ) -> torch.Tensor:
        raise NotImplementedError

    def encode_modality(
        self,
        modality: str,
        inputs: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
        encoder_override: Optional[nn.Module] = None,
    ) -> torch.Tensor:
        """Encode one modality without consulting any other raw modality."""

        self._validate_modality(modality)
        encoder = self.encoders[modality] if encoder_override is None else encoder_override
        feature = self._encode_with(modality, encoder, inputs, lengths)
        self._validate_feature(modality, feature)
        return feature

    def fuse_encoded(self, encoded: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Classify a complete mapping of already-encoded modality features."""

        if set(encoded) != set(self.modality_names):
            raise ValueError(
                "fuse_encoded requires exactly {}; got {}".format(
                    self.modality_names, tuple(encoded.keys())
                )
            )
        batch_size = None
        ordered = []
        for modality in self.modality_names:
            feature = encoded[modality]
            self._validate_feature(modality, feature)
            if batch_size is None:
                batch_size = feature.size(0)
            elif feature.size(0) != batch_size:
                raise ValueError("encoded feature batch sizes do not match")
            ordered.append(feature)
        return self.head(torch.cat(ordered, dim=1))

    def classify_masked_feature(
        self,
        target_modality: str,
        target_feature: torch.Tensor,
        missing_value: str = "mask",
    ) -> torch.Tensor:
        """Classify one encoded target feature with masked/zero missing slots."""

        self._validate_modality(target_modality)
        self._validate_feature(target_modality, target_feature)
        batch_size = target_feature.size(0)
        encoded: Dict[str, torch.Tensor] = {}
        for modality in self.modality_names:
            if modality == target_modality:
                encoded[modality] = target_feature
            elif missing_value == "mask":
                if not self.has_learnable_masks:
                    raise RuntimeError("learnable masks were not created for this model")
                encoded[modality] = self.mask_tokens[modality].unsqueeze(0).expand(batch_size, -1)
            elif missing_value == "zero":
                encoded[modality] = target_feature.new_zeros((batch_size, self.feature_dims[modality]))
            else:
                raise ValueError("missing_value must be 'mask' or 'zero'")
        return self.fuse_encoded(encoded)

    def forward_masked(
        self,
        target_modality: str,
        target_inputs: torch.Tensor,
        target_lengths: Optional[torch.Tensor] = None,
        encoder_override: Optional[nn.Module] = None,
        detach_target_feature: bool = False,
        missing_value: str = "mask",
    ) -> torch.Tensor:
        """Canonical lower-level forward: target raw input only.

        ``encoder_override`` is used for a persistent auxiliary U encoder.  If
        ``detach_target_feature`` is true, U is excluded from the outer graph
        while the shared head and masks still receive gradients.
        """

        feature = self.encode_modality(
            target_modality,
            target_inputs,
            lengths=target_lengths,
            encoder_override=encoder_override,
        )
        if detach_target_feature:
            feature = feature.detach()
        return self.classify_masked_feature(
            target_modality, feature, missing_value=missing_value
        )

    def forward_raw_pad_zero(
        self,
        target_modality: str,
        inputs: Mapping[str, torch.Tensor],
        lengths: Optional[Mapping[str, torch.Tensor]] = None,
        encoder_override: Optional[nn.Module] = None,
        detach_target_feature: bool = False,
    ) -> torch.Tensor:
        """Historical raw-pad-zero lower forward used only by an ablation.

        Unlike :meth:`forward_masked`, this API deliberately receives every raw
        modality, replaces every non-target raw tensor with zeros, and executes
        every encoder.  Keeping this behavior behind a separately named method
        makes it impossible to mistake the protocol ablation for the canonical
        target-only simplified-mask path.
        """

        self._validate_modality(target_modality)
        if set(inputs) != set(self.modality_names):
            raise ValueError(
                "forward_raw_pad_zero requires exactly {}; got {}".format(
                    self.modality_names, tuple(inputs.keys())
                )
            )
        lengths = {} if lengths is None else lengths
        unknown_lengths = set(lengths) - set(self.modality_names)
        if unknown_lengths:
            raise ValueError("unknown length metadata: {}".format(sorted(unknown_lengths)))

        encoded = OrderedDict()
        for modality in self.modality_names:
            raw = inputs[modality]
            if modality != target_modality:
                raw = torch.zeros_like(raw)
            feature = self.encode_modality(
                modality,
                raw,
                lengths=lengths.get(modality),
                encoder_override=encoder_override if modality == target_modality else None,
            )
            if modality == target_modality and detach_target_feature:
                feature = feature.detach()
            encoded[modality] = feature
        return self.fuse_encoded(encoded)

    def forward_literal_zero(
        self,
        target_modality: str,
        target_inputs: torch.Tensor,
        target_lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        feature = self.encode_modality(target_modality, target_inputs, target_lengths)
        return self.classify_masked_feature(target_modality, feature, missing_value="zero")

    def forward_fused(
        self,
        inputs: Mapping[str, torch.Tensor],
        lengths: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Encode every modality for the ordinary fused outer loss."""

        if set(inputs) != set(self.modality_names):
            raise ValueError(
                "forward_fused requires exactly {}; got {}".format(
                    self.modality_names, tuple(inputs.keys())
                )
            )
        lengths = {} if lengths is None else lengths
        unknown_lengths = set(lengths) - set(self.modality_names)
        if unknown_lengths:
            raise ValueError("unknown length metadata: {}".format(sorted(unknown_lengths)))
        encoded = OrderedDict()
        for modality in self.modality_names:
            encoded[modality] = self.encode_modality(
                modality, inputs[modality], lengths.get(modality)
            )
        return self.fuse_encoded(encoded)

    def forward(
        self,
        inputs: Mapping[str, torch.Tensor],
        lengths: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        return self.forward_fused(inputs, lengths)

    def theta_parameters(self) -> Iterable[nn.Parameter]:
        return self.encoders.parameters()

    def shared_parameters(self) -> Iterable[nn.Parameter]:
        for parameter in self.head.parameters():
            yield parameter
        if self.has_learnable_masks:
            for parameter in self.mask_tokens.parameters():
                yield parameter

    def mask_parameters(self) -> Iterable[nn.Parameter]:
        """Yield learnable missing-slot parameters, or an empty iterator.

        Fixed-zero and raw-pad-zero BiLevel ablations intentionally create no
        mask parameters while retaining persistent auxiliary U encoders.
        """

        if self.has_learnable_masks:
            for parameter in self.mask_tokens.parameters():
                yield parameter

    def core_parameters(self) -> Iterable[nn.Parameter]:
        for parameter in self.encoders.parameters():
            yield parameter
        for parameter in self.head.parameters():
            yield parameter

    def core_state_dict(self) -> "OrderedDict[str, torch.Tensor]":
        """Return common Normal/BiLevel weights, excluding mask parameters."""

        return OrderedDict(
            (key, value) for key, value in self.state_dict().items()
            if not key.startswith("mask_tokens.")
        )

    def core_signature(self) -> Tuple[Tuple[str, Tuple[int, ...]], ...]:
        return tuple((key, tuple(value.shape)) for key, value in self.core_state_dict().items())

    def auxiliary_signature(self) -> Tuple[Tuple[str, Tuple[int, ...]], ...]:
        if not self.has_learnable_masks:
            return ()
        return tuple(
            ("mask_tokens." + name, tuple(self.mask_tokens[name].shape))
            for name in self.modality_names
        )

    def head_linear_shapes(self) -> Tuple[Tuple[int, int], ...]:
        return tuple(
            (module.in_features, module.out_features)
            for module in self.head.modules() if isinstance(module, nn.Linear)
        )

    def _validate_modality(self, modality: str) -> None:
        if modality not in self.modality_names:
            raise KeyError("unknown modality {!r}; expected {}".format(modality, self.modality_names))

    def _validate_feature(self, modality: str, feature: torch.Tensor) -> None:
        if feature.ndim != 2 or feature.size(1) != self.feature_dims[modality]:
            raise ValueError(
                "{} encoder must return [batch, {}], got {}".format(
                    modality, self.feature_dims[modality], tuple(feature.shape)
                )
            )


_AV_DATASET_SPECS = {
    "AVMNIST": (HeadSpec(10, (100,), 0.0), "image"),
    "CREMAD": (HeadSpec(6), "clip"),
    "KINETICSSOUNDS": (HeadSpec(31, (512,), 0.1), "clip"),
    "VGGSOUND": (HeadSpec(309), "clip"),
    "RAVDESS": (HeadSpec(8), "clip"),
    "MSPIMPROV": (HeadSpec(4, (512,), 0.1), "clip"),
}


def _canonical_dataset_name(dataset: str) -> str:
    return "".join(character for character in dataset.upper() if character.isalnum())


class AVResNetSimplifiedMaskModel(CanonicalSimplifiedMaskModel):
    """Configurable Audio/Visual ResNet-18 + concat shared-head template.

    Canonical visual clip layout is ``[B, C, T, H, W]``.  One shared visual
    encoder processes all frames; the resulting 512-d frame features are
    deterministically mean-pooled over ``T``.  AV-MNIST instead uses a single
    grayscale image ``[B, 1, H, W]``.
    """

    feature_dim = 512

    def __init__(
        self,
        head_spec: HeadSpec,
        visual_input_kind: str,
        create_masks: bool = True,
        encoders: Optional[Mapping[str, nn.Module]] = None,
        dataset: str = "custom",
    ) -> None:
        if visual_input_kind not in ("image", "clip"):
            raise ValueError("visual_input_kind must be 'image' or 'clip'")
        if encoders is None:
            encoders = {
                "audio": resnet18(modality="audio"),
                "visual": resnet18(modality="image" if visual_input_kind == "image" else "visual"),
            }
        self.dataset = dataset
        self.visual_input_kind = visual_input_kind
        self.head_spec = head_spec
        super().__init__(
            modality_names=("audio", "visual"),
            feature_dims={"audio": self.feature_dim, "visual": self.feature_dim},
            encoders=encoders,
            head=_build_head(2 * self.feature_dim, head_spec),
            create_masks=create_masks,
        )

    @classmethod
    def for_dataset(
        cls,
        dataset: str,
        create_masks: bool = True,
        encoders: Optional[Mapping[str, nn.Module]] = None,
        head_spec: Optional[HeadSpec] = None,
    ) -> "AVResNetSimplifiedMaskModel":
        key = _canonical_dataset_name(dataset)
        if key not in _AV_DATASET_SPECS:
            raise KeyError("unsupported A/V dataset {!r}".format(dataset))
        canonical_head, visual_kind = _AV_DATASET_SPECS[key]
        return cls(
            head_spec=canonical_head if head_spec is None else head_spec,
            visual_input_kind=visual_kind,
            create_masks=create_masks,
            encoders=encoders,
            dataset=key,
        )

    def _encode_with(
        self,
        modality: str,
        encoder: nn.Module,
        inputs: torch.Tensor,
        lengths: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if lengths is not None:
            raise ValueError("A/V ResNet inputs do not accept sequence lengths")
        if modality == "audio":
            if inputs.ndim != 4:
                raise ValueError("audio input must have shape [B, C, H, W]")
            encoded = encoder(inputs)
            return torch.flatten(F.adaptive_avg_pool2d(encoded, 1), 1)

        if self.visual_input_kind == "image":
            if inputs.ndim != 4:
                raise ValueError("visual image input must have shape [B, C, H, W]")
            encoded = encoder(inputs)
            return torch.flatten(F.adaptive_avg_pool2d(encoded, 1), 1)

        if inputs.ndim != 5:
            raise ValueError("visual clip input must have shape [B, C, T, H, W]")
        batch_size, _, frame_count, _, _ = inputs.shape
        if frame_count <= 0:
            raise ValueError("visual clips must contain at least one frame")
        encoded = encoder(inputs)
        frame_features = torch.flatten(F.adaptive_avg_pool2d(encoded, 1), 1)
        if frame_features.size(0) != batch_size * frame_count:
            raise ValueError(
                "visual encoder must emit one feature map per frame; expected {}, got {}".format(
                    batch_size * frame_count, frame_features.size(0)
                )
            )
        return frame_features.reshape(batch_size, frame_count, -1).mean(dim=1)


class AVResNetSumFusionAblationModel(AVResNetSimplifiedMaskModel):
    """CREMA-D's historical per-modality-logit sum fusion ablation.

    This reuses the canonical A/V ResNet encoders and pooling verbatim.  The
    only architecture change is the registered ambiguity arm from a shared
    ``Linear(1024, 6)`` over concatenated features to two ``Linear(512, 6)``
    classifiers whose logits are summed, matching ``AVClassifier_Sum``.
    """

    def __init__(
        self,
        *,
        create_masks: bool = True,
        encoders: Optional[Mapping[str, nn.Module]] = None,
    ) -> None:
        super().__init__(
            head_spec=HeadSpec(6),
            visual_input_kind="clip",
            create_masks=create_masks,
            encoders=encoders,
            dataset="CREMAD",
        )
        self.head = nn.ModuleDict(
            OrderedDict(
                (
                    ("audio", nn.Linear(self.feature_dim, 6, bias=True)),
                    ("visual", nn.Linear(self.feature_dim, 6, bias=True)),
                )
            )
        )

    def fuse_encoded(self, encoded: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if set(encoded) != set(self.modality_names):
            raise ValueError("sum fusion requires exactly audio and visual features")
        for modality in self.modality_names:
            self._validate_feature(modality, encoded[modality])
        if encoded["audio"].size(0) != encoded["visual"].size(0):
            raise ValueError("encoded feature batch sizes do not match")
        return self.head["audio"](encoded["audio"]) + self.head["visual"](
            encoded["visual"]
        )

    def head_linear_shapes(self) -> Tuple[Tuple[int, int], ...]:
        return tuple(
            (self.head[name].in_features, self.head[name].out_features)
            for name in self.modality_names
        )


class PaddingAwareTransformerEncoder(nn.Module):
    """1x1 projection + H8/L4 Transformer + padding-aware mean pooling."""

    def __init__(
        self,
        input_dim: int,
        d_model: int = 768,
        nhead: int = 8,
        num_layers: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if nhead != 8 or num_layers != 4:
            raise ValueError(
                "paper-first sequence template is fixed to H=8 attention heads and L=4 layers"
            )
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead")
        self.input_dim = int(input_dim)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.num_layers = int(num_layers)
        self.input_projection = nn.Conv1d(self.input_dim, self.d_model, kernel_size=1, bias=False)
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=4 * self.d_model,
            dropout=dropout,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=self.num_layers)

    def forward(self, values: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if values.ndim != 3 or values.size(2) != self.input_dim:
            raise ValueError(
                "sequence input must have shape [B, L, {}], got {}".format(
                    self.input_dim, tuple(values.shape)
                )
            )
        if lengths is None:
            raise ValueError("padding-aware Transformer requires target-side lengths")
        if lengths.ndim != 1 or lengths.size(0) != values.size(0):
            raise ValueError("lengths must have shape [B]")
        lengths = lengths.to(device=values.device, dtype=torch.long)
        sequence_length = values.size(1)
        if torch.any(lengths < 1) or torch.any(lengths > sequence_length):
            raise ValueError("every sequence length must satisfy 1 <= length <= padded length")

        positions = torch.arange(sequence_length, device=values.device).unsqueeze(0)
        padding_mask = positions >= lengths.unsqueeze(1)  # True means ignored by attention.
        projected = self.input_projection(values.transpose(1, 2)).permute(2, 0, 1)
        encoded = self.transformer(projected, src_key_padding_mask=padding_mask).permute(1, 0, 2)
        valid = (~padding_mask).unsqueeze(2).to(dtype=encoded.dtype)
        return (encoded * valid).sum(dim=1) / lengths.unsqueeze(1).to(dtype=encoded.dtype)


_SEQUENCE_DATASET_SPECS = {
    "URFUNNY": (
        OrderedDict((("audio", 81), ("visual", 371), ("text", 300))),
        HeadSpec(2, (1024,), 0.0),
    ),
    "IEMOCAP": (
        OrderedDict((("text", 300), ("audio", 74))),
        HeadSpec(4, (512,), 0.1),
    ),
    "CMUMOSI": (
        OrderedDict((("text", 300), ("audio", 74))),
        HeadSpec(2, (512,), 0.1),
    ),
}


class SequenceTransformerSimplifiedMaskModel(CanonicalSimplifiedMaskModel):
    """Canonical two/three-modality H8/L4 sequence Transformer template."""

    def __init__(
        self,
        input_dims: Mapping[str, int],
        head_spec: HeadSpec,
        create_masks: bool = True,
        d_model: int = 768,
        nhead: int = 8,
        num_layers: int = 4,
        transformer_dropout: float = 0.1,
        encoders: Optional[Mapping[str, nn.Module]] = None,
        dataset: str = "custom",
    ) -> None:
        if len(input_dims) not in (2, 3):
            raise ValueError("sequence template supports exactly 2 or 3 modalities")
        if nhead != 8 or num_layers != 4:
            raise ValueError("canonical sequence template requires H=8 and L=4")
        ordered_dims = OrderedDict((name, int(width)) for name, width in input_dims.items())
        if any(width <= 0 for width in ordered_dims.values()):
            raise ValueError("sequence input dimensions must be positive")
        if d_model <= 0 or d_model % nhead:
            raise ValueError("d_model must be positive and divisible by H=8")
        if encoders is None:
            encoders = OrderedDict(
                (
                    name,
                    PaddingAwareTransformerEncoder(
                        width,
                        d_model=d_model,
                        nhead=nhead,
                        num_layers=num_layers,
                        dropout=transformer_dropout,
                    ),
                )
                for name, width in ordered_dims.items()
            )
        self.dataset = dataset
        self.input_dims = ordered_dims
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.num_layers = int(num_layers)
        self.head_spec = head_spec
        super().__init__(
            modality_names=tuple(ordered_dims),
            feature_dims={name: self.d_model for name in ordered_dims},
            encoders=encoders,
            head=_build_head(len(ordered_dims) * self.d_model, head_spec),
            create_masks=create_masks,
        )

    @classmethod
    def for_dataset(
        cls,
        dataset: str,
        create_masks: bool = True,
        encoders: Optional[Mapping[str, nn.Module]] = None,
        head_spec: Optional[HeadSpec] = None,
        transformer_dropout: float = 0.1,
    ) -> "SequenceTransformerSimplifiedMaskModel":
        key = _canonical_dataset_name(dataset)
        if key not in _SEQUENCE_DATASET_SPECS:
            raise KeyError("unsupported sequence dataset {!r}".format(dataset))
        input_dims, canonical_head = _SEQUENCE_DATASET_SPECS[key]
        return cls(
            input_dims=input_dims,
            head_spec=canonical_head if head_spec is None else head_spec,
            create_masks=create_masks,
            d_model=768,
            nhead=8,
            num_layers=4,
            transformer_dropout=transformer_dropout,
            encoders=encoders,
            dataset=key,
        )

    def _encode_with(
        self,
        modality: str,
        encoder: nn.Module,
        inputs: torch.Tensor,
        lengths: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if lengths is None:
            raise ValueError("{} target input is missing required lengths".format(modality))
        return encoder(inputs, lengths)


__all__ = [
    "AVResNetSimplifiedMaskModel",
    "AVResNetSumFusionAblationModel",
    "CanonicalSimplifiedMaskModel",
    "HeadSpec",
    "PaddingAwareTransformerEncoder",
    "SequenceTransformerSimplifiedMaskModel",
]
