"""MOSI/UR-Funny bindings for the shared baseline engines."""
from types import SimpleNamespace
from dataloader.cmu_mosi_v1 import CMUMOSIDataGate, CMUMOSIFusedDataset, collate_fused as mosi_collate
from dataloader.urfunny_v1 import URFunnyDataGate, URFunnyFusedDataset, collate_fused as funny_collate
from model.simplified_mask import SequenceTransformerSimplifiedMaskModel
from tasks.cremad_baselines import DatasetBinding


def mosi_gate(root, *, split_variant):
    if split_variant != "primary":
        raise ValueError("MOSI requires the official split")
    return CMUMOSIDataGate(root)


def funny_gate(root, *, split_variant):
    if split_variant != "primary":
        raise ValueError("UR-Funny requires the official split")
    return URFunnyDataGate(root)


def build_mosi(config):
    return SequenceTransformerSimplifiedMaskModel.for_dataset("CMU-MOSI", create_masks=False)


def build_urfunny(config):
    return SequenceTransformerSimplifiedMaskModel.for_dataset("UR-Funny", create_masks=False)


MOSI_BINDING = DatasetBinding(
    name="CMU_MOSI", protocol_id="mosi_related_work_baselines_v1", labels=(0, 1),
    num_classes=2, gate_factory=mosi_gate, dataset_factory=CMUMOSIFusedDataset,
    collate=mosi_collate, core_config_factory=SimpleNamespace,
    head_linear_shapes=((1536, 512), (512, 2)),
)
URFUNNY_BINDING = DatasetBinding(
    name="URFUNNY", protocol_id="urfunny_related_work_baselines_v1", labels=(0, 1),
    num_classes=2, gate_factory=funny_gate, dataset_factory=URFunnyFusedDataset,
    collate=funny_collate, core_config_factory=SimpleNamespace,
    head_linear_shapes=((2304, 1024), (1024, 2)),
)
