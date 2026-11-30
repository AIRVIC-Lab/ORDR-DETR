from mmrotate.utils import register_all_modules

register_all_modules(init_default_scope=False)

from .angle_weighted_l1_loss import AngleWeightedL1Loss  # noqa: E402
from .fair1m_dataset import FAIR1MDataset
from .fair1m_metric import FAIR1MMetric
from .mar20_dataset import MAR20Dataset
from .match_cost import RBBoxL1Cost, RotatedIoUCost
from .resnet import ResNetV1dPaddle
from .rotated_bbox_overlaps_2d import RBboxOverlaps2D
from .rotated_iou_loss import RotatedIoULoss
from .rotated_multi_scale_deform_attn import \
    RotatedMultiScaleDeformableAttention
from .rotated_rtdetr_layers import (
    RotatedCdnQueryGenerator,
    RotatedDeformableDetrTransformerDecoder,
    RotatedDeformableDetrTransformerDecoderLayer,
    RotatedDinoTransformerDecoder,
    RotatedRTDETRTransformerDecoder)
from .rotated_detr_head import RotatedDETRHead
from .rotated_rtdetr import RotatedRTDETR
from .rotated_rtdetr_head import RotatedRTDETRHead
from .rtdetr_encoder import RTDETRFPN, RTDETRHybridEncoder
from .rtdetr_varifocal_loss import RTDETRVarifocalLoss

__all__ = [
    'AngleWeightedL1Loss',
    'FAIR1MDataset',
    'FAIR1MMetric',
    'MAR20Dataset',
    'RBBoxL1Cost',
    'RBboxOverlaps2D',
    'RTDETRFPN',
    'RTDETRHybridEncoder',
    'RTDETRVarifocalLoss',
    'ResNetV1dPaddle',
    'RotatedCdnQueryGenerator',
    'RotatedDETRHead',
    'RotatedDeformableDetrTransformerDecoder',
    'RotatedDeformableDetrTransformerDecoderLayer',
    'RotatedDinoTransformerDecoder',
    'RotatedIoUCost',
    'RotatedIoULoss',
    'RotatedMultiScaleDeformableAttention',
    'RotatedRTDETR',
    'RotatedRTDETRHead',
    'RotatedRTDETRTransformerDecoder',
]
