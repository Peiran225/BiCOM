"""AV-MNIST binding using the same canonical core as BiLevel."""
from types import SimpleNamespace
from dataloader.avmnist_v1 import AVMNISTDataGate, AVMNISTFusedDataset, collate_fused
from model.simplified_mask import AVResNetSimplifiedMaskModel
from tasks.cremad_baselines import DatasetBinding


def gate(root, *, split_variant):
    if split_variant != 'primary':
        raise ValueError('AV-MNIST uses the prepared official train/validation split')
    return AVMNISTDataGate(root)


def build_model(config):
    return AVResNetSimplifiedMaskModel.for_dataset('AVMNIST', create_masks=False)


AVMNIST_BINDING = DatasetBinding(
    name='AVMNIST', protocol_id='avmnist_related_work_baselines_v1', labels=tuple(range(10)),
    num_classes=10, gate_factory=gate, dataset_factory=AVMNISTFusedDataset, collate=collate_fused,
    core_config_factory=SimpleNamespace, head_linear_shapes=((1024,100),(100,10)),
)
