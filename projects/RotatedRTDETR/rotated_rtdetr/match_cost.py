# Copyright (c) OpenMMLab. All rights reserved.
from typing import Optional, Union

import numpy as np
import torch
from mmdet.models.task_modules.assigners.match_cost import BaseMatchCost
from mmdet.structures.bbox import BaseBoxes
from mmengine.structures import InstanceData
from torch import Tensor

from mmrotate.registry import TASK_UTILS

from .rotated_bbox_overlaps import rbbox_overlaps


@TASK_UTILS.register_module(force=True)
class RBBoxL1Cost(BaseMatchCost):

    def __init__(self,
                 box_format: str = 'xywha',
                 angle_weight: Optional[float] = 1.0,
                 weight: Union[float, int] = 1.) -> None:
        super().__init__(weight=weight)
        assert box_format == 'xywha'
        self.box_format = box_format
        self.angle_weight = angle_weight

    def __call__(self,
                 pred_instances: InstanceData,
                 gt_instances: InstanceData,
                 img_meta: Optional[dict] = None,
                 **kwargs) -> Tensor:
        pred_bboxes = pred_instances.bboxes
        gt_bboxes = gt_instances.bboxes
        img_h, img_w = img_meta['img_shape']
        factor = gt_bboxes.new_tensor(
            [img_w, img_h, img_w, img_h, np.pi]).unsqueeze(0)
        gt_bboxes = gt_bboxes / factor
        pred_bboxes = pred_bboxes / factor
        gt_bboxes[..., -1] = gt_bboxes[..., -1] * self.angle_weight
        pred_bboxes[..., -1] = pred_bboxes[..., -1] * self.angle_weight
        return torch.cdist(pred_bboxes, gt_bboxes, p=1) * self.weight


@TASK_UTILS.register_module(force=True)
class RotatedIoUCost(BaseMatchCost):

    def __init__(self, iou_mode: str = 'iou', weight: Union[float, int] = 1.):
        super().__init__(weight=weight)
        self.iou_mode = iou_mode

    def __call__(self,
                 pred_instances: InstanceData,
                 gt_instances: InstanceData,
                 img_meta: Optional[dict] = None,
                 **kwargs) -> Tensor:
        pred_bboxes = pred_instances.bboxes
        gt_bboxes = gt_instances.bboxes
        if isinstance(pred_bboxes, BaseBoxes):
            pred_bboxes = pred_bboxes.tensor
        if isinstance(gt_bboxes, BaseBoxes):
            gt_bboxes = gt_bboxes.tensor
        output_dtype = pred_bboxes.dtype
        if output_dtype in (torch.float16, torch.bfloat16):
            pred_bboxes = pred_bboxes.float()
            gt_bboxes = gt_bboxes.float()
        overlaps = rbbox_overlaps(
            pred_bboxes, gt_bboxes, mode=self.iou_mode, is_aligned=False)
        return (-overlaps * self.weight).to(output_dtype)
