# Copyright (c) OpenMMLab. All rights reserved.
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from mmrotate.registry import MODELS
from mmdet.models.losses.utils import weighted_loss


@weighted_loss
def angle_weighted_l1_loss(pred: Tensor,
                           target: Tensor,
                           angle_weight: float = 1.0,
                           bbox_weight: float = 1.0) -> Tensor:
    """Angle-weighted L1 loss.

    Args:
        pred (Tensor): The prediction of rotated bboxes with shape (N, 5),
            containing [x, y, w, h, angle].
        target (Tensor): The learning target of rotated bboxes with shape (N, 5),
            containing [x, y, w, h, angle].
        angle_weight (float): Weight for the angle dimension. Defaults to 1.0.
        bbox_weight (float): Weight for bbox dimensions (x, y, w, h). Defaults to 1.0.

    Returns:
        Tensor: Element-wise loss
    """
    if target.numel() == 0:
        return pred.sum() * 0

    assert pred.size() == target.size()
    assert pred.size(
        -1) == 5, f"Expected last dimension to be 5, got {pred.size(-1)}"

    loss = torch.abs(pred - target)

    loss_bbox = loss[..., :4] * bbox_weight
    loss_angle = loss[..., 4:] * angle_weight
    loss = torch.cat([loss_bbox, loss_angle], dim=-1)

    return loss


@MODELS.register_module(force=True)
class AngleWeightedL1Loss(nn.Module):
    """Angle-weighted L1 loss for rotated bounding boxes.

    This loss function allows setting different weights for different dimensions
    of rotated bounding boxes (x, y, w, h, angle), with special emphasis on
    the angle dimension which is crucial for rotated object detection.

    Args:
        angle_weight (float): Weight for the angle dimension. Defaults to 1.0.
        bbox_weight (float): Weight for bbox dimensions (x, y, w, h). Defaults to 1.0.
        reduction (str): The method to reduce the loss. Options are "none", 
            "mean" and "sum". Defaults to "mean".
        loss_weight (float): The overall weight of the loss. Defaults to 1.0.
    """

    def __init__(self,
                 angle_weight: float = 1.0,
                 bbox_weight: float = 1.0,
                 reduction: str = 'mean',
                 loss_weight: float = 1.0) -> None:
        super().__init__()
        self.angle_weight = angle_weight
        self.bbox_weight = bbox_weight
        self.reduction = reduction
        self.loss_weight = loss_weight

    def forward(self,
                pred: Tensor,
                target: Tensor,
                weight: Optional[Tensor] = None,
                avg_factor: Optional[int] = None,
                reduction_override: Optional[str] = None) -> Tensor:
        """Forward function.

        Args:
            pred (Tensor): The prediction of rotated bboxes with shape (N, 5),
                containing [x, y, w, h, angle].
            target (Tensor): The learning target of rotated bboxes with shape (N, 5),
                containing [x, y, w, h, angle].
            weight (Tensor, optional): The weight of loss for each prediction.
                Defaults to None.
            avg_factor (int, optional): Average factor that is used to average
                the loss. Defaults to None.
            reduction_override (str, optional): The reduction method used to
                override the original reduction method of the loss.
                Defaults to None.

        Returns:
            Tensor: Calculated loss
        """
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = reduction_override if reduction_override else self.reduction

        loss_bbox = self.loss_weight * angle_weighted_l1_loss(
            pred,
            target,
            weight,
            angle_weight=self.angle_weight,
            bbox_weight=self.bbox_weight,
            reduction=reduction,
            avg_factor=avg_factor)

        return loss_bbox
