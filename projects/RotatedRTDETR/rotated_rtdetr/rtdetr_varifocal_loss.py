# Copyright (c) OpenMMLab. All rights reserved.
from typing import Optional

import torch.nn.functional as F
from mmdet.models.losses import VarifocalLoss
from mmdet.models.losses.utils import weight_reduce_loss
from torch import Tensor

from mmrotate.registry import MODELS


def rtdetr_varifocal_loss(pred: Tensor,
                          target: Tensor,
                          weight: Optional[Tensor] = None,
                          alpha: float = 0.75,
                          gamma: float = 2.0,
                          iou_weighted: bool = True,
                          reduction: str = 'mean',
                          avg_factor: Optional[int] = None) -> Tensor:
    assert pred.size() == target.size()
    pred_sigmoid = pred.sigmoid()
    target = target.type_as(pred)

    if iou_weighted:
        focal_weight = target * (target > 0).type_as(pred) + \
            alpha * pred_sigmoid.pow(gamma) * (target <= 0).type_as(pred)
    else:
        raise NotImplementedError

    loss = F.binary_cross_entropy_with_logits(
        pred, target, reduction='none') * focal_weight
    return weight_reduce_loss(loss, weight, reduction, avg_factor)


@MODELS.register_module(force=True)
class RTDETRVarifocalLoss(VarifocalLoss):

    def forward(self,
                pred: Tensor,
                target: Tensor,
                weight: Optional[Tensor] = None,
                avg_factor: Optional[int] = None,
                reduction_override: Optional[str] = None) -> Tensor:
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = reduction_override if reduction_override else self.reduction
        loss_cls = self.loss_weight * rtdetr_varifocal_loss(
            pred,
            target,
            weight=weight,
            alpha=self.alpha,
            gamma=self.gamma,
            iou_weighted=self.iou_weighted,
            reduction=reduction,
            avg_factor=avg_factor)
        return loss_cls
