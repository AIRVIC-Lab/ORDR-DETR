# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from mmcv.ops import batched_nms
from mmdet.models.dense_heads import DETRHead
from mmdet.models.losses import QualityFocalLoss
from mmdet.structures.bbox import get_box_tensor
from mmdet.utils import InstanceList, reduce_mean
from mmengine.structures import InstanceData
from torch import Tensor

from mmrotate.registry import MODELS
from mmrotate.structures import RotatedBoxes
from mmrotate.structures.bbox import rbox2hbox

from .rotated_bbox_overlaps import rbbox_overlaps
from .rotated_rtdetr_layers import (denormalize_rotated_angle,
                                    normalize_rotated_angle)


@MODELS.register_module(force=True)
class RotatedDETRHead(DETRHead):

    def __init__(self,
                 angle_version: str = 'le90',
                 *args,
                 **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.angle_version = angle_version

    def _build_avg_factor_tensor(self,
                                 value: float,
                                 ref_tensor: Tensor,
                                 sync: bool = False) -> Tensor:
        avg_factor = ref_tensor.new_tensor([value]) if sync else \
            ref_tensor.new_tensor(value)
        if sync:
            avg_factor = reduce_mean(avg_factor)
        return avg_factor.clamp_min_(1.)

    @staticmethod
    def _get_batch_bbox_factors(batch_bboxes: Tensor,
                                batch_img_metas: List[dict]) -> Tensor:
        num_imgs = len(batch_img_metas)
        batch_bboxes = batch_bboxes.reshape(num_imgs, -1, 5)
        factors = batch_bboxes.new_tensor([[
            img_meta['img_shape'][1], img_meta['img_shape'][0],
            img_meta['img_shape'][1], img_meta['img_shape'][0]
        ] for img_meta in batch_img_metas])
        return batch_bboxes, factors[:, None, :]

    def loss_by_feat_single(self, cls_scores: Tensor, bbox_preds: Tensor,
                            batch_gt_instances: InstanceList,
                            batch_img_metas: List[dict]) -> Tuple[Tensor, Optional[Tensor], Tensor]:
        """Loss function for outputs from a single decoder layer of a single
        feature level.

        Args:
            cls_scores (Tensor): Box score logits from a single decoder layer
                for all images, has shape (bs, num_queries, cls_out_channels).
            bbox_preds (Tensor): Sigmoid outputs from a single decoder layer
                for all images, with normalized coordinate format
                ``(cx, cy, w, h, angle_norm)`` and shape
                (bs, num_queries, 5).
            batch_gt_instances (list[:obj:`InstanceData`]): Batch of
                gt_instance. It usually includes ``bboxes`` and ``labels``
                attributes.
            batch_img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.

        Returns:
            Tuple[Tensor]: A tuple including `loss_cls`, `loss_box` and
            `loss_iou`.
        """
        num_imgs = cls_scores.size(0)
        cls_scores_list = [cls_scores[i] for i in range(num_imgs)]
        bbox_preds_list = [bbox_preds[i] for i in range(num_imgs)]
        cls_reg_targets = self.get_targets(cls_scores_list, bbox_preds_list,
                                           batch_gt_instances, batch_img_metas)
        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         num_total_pos, num_total_neg) = cls_reg_targets
        labels = torch.cat(labels_list, 0)
        label_weights = torch.cat(label_weights_list, 0)
        bbox_targets = torch.cat(bbox_targets_list, 0)
        bbox_weights = torch.cat(bbox_weights_list, 0)

        # classification loss
        cls_scores = cls_scores.reshape(-1, self.cls_out_channels)
        # construct weighted avg_factor to match with the official DETR repo
        cls_avg_factor = num_total_pos * 1.0 + \
            num_total_neg * self.bg_cls_weight
        cls_avg_factor = self._build_avg_factor_tensor(
            cls_avg_factor, cls_scores, sync=self.sync_cls_avg_factor)

        if isinstance(self.loss_cls, QualityFocalLoss):
            bg_class_ind = self.num_classes
            pos_inds = ((labels >= 0)
                        & (labels < bg_class_ind)).nonzero().squeeze(1)
            scores = label_weights.new_zeros(labels.shape)
            decode_bbox_targets = self._unnormalize_batch_rbboxes(bbox_targets,
                                                                  batch_img_metas,
                                                                  self.angle_version)
            pos_decode_bbox_targets = decode_bbox_targets[pos_inds]
            decode_bbox_preds = self._unnormalize_batch_rbboxes(bbox_preds.reshape(-1, 5), batch_img_metas,
                                                                self.angle_version)
            pos_decode_bbox_pred = decode_bbox_preds[pos_inds]
            scores[pos_inds] = rbbox_overlaps(
                pos_decode_bbox_pred.detach(),
                pos_decode_bbox_targets,
                is_aligned=True)
            loss_cls = self.loss_cls(
                cls_scores, (labels, scores),
                label_weights,
                avg_factor=cls_avg_factor)
        else:
            loss_cls = self.loss_cls(
                cls_scores, labels, label_weights, avg_factor=cls_avg_factor)

        # Compute the average number of gt boxes across all gpus, for
        # normalization purposes
        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()

        # DETR regresses normalized rotated boxes, so we re-scale them to the
        # image space before calculating IoU loss.
        bbox_preds = bbox_preds.reshape(-1, 5)  # xywha normalized
        bboxes = self._unnormalize_batch_rbboxes(bbox_preds, batch_img_metas,
                                                 self.angle_version)
        bboxes_gt = self._unnormalize_batch_rbboxes(bbox_targets,
                                                    batch_img_metas,
                                                    self.angle_version)

        # regression IoU loss, defaultly GIoU loss
        loss_iou = self.loss_iou(
            bboxes, bboxes_gt, bbox_weights, avg_factor=num_total_pos)

        # regression L1 loss:
        loss_bbox = self.loss_bbox(
            bbox_preds, bbox_targets, bbox_weights, avg_factor=num_total_pos)

        return loss_cls, loss_bbox, loss_iou

    def _get_targets_single(self, cls_score: Tensor, bbox_pred: Tensor,
                            gt_instances: InstanceData,
                            img_meta: dict) -> tuple:
        """Compute regression and classification targets for one image.

        Outputs from a single decoder layer of a single feature level are used.

        Args:
            cls_score (Tensor): Box score logits from a single decoder layer
                for one image. Shape [num_queries, cls_out_channels].
            bbox_pred (Tensor): Sigmoid outputs from a single decoder layer
                for one image, with normalized coordinate format
                ``(cx, cy, w, h, angle_norm)`` and shape [num_queries, 5].
            gt_instances (:obj:`InstanceData`): Ground truth of instance
                annotations. It should includes ``bboxes`` and ``labels``
                attributes.
            img_meta (dict): Meta information for one image.

        Returns:
            tuple[Tensor]: a tuple containing the following for one image.

            - labels (Tensor): Labels of each image.
            - label_weights (Tensor]): Label weights of each image.
            - bbox_targets (Tensor): BBox targets of each image.
            - bbox_weights (Tensor): BBox weights of each image.
            - pos_inds (Tensor): Sampled positive indices for each image.
            - neg_inds (Tensor): Sampled negative indices for each image.
        """
        num_bboxes = bbox_pred.size(0)
        bbox_pred = self._unnormalize_rbbox(bbox_pred, img_meta,
                                            self.angle_version)
        gt_bboxes = gt_instances.bboxes.regularize_boxes(self.angle_version)
        gt_labels = gt_instances.labels

        # assigner and sampler
        assign_result = self.assigner.assign(
            pred_instances=InstanceData(scores=cls_score, bboxes=bbox_pred),
            gt_instances=InstanceData(labels=gt_labels, bboxes=gt_bboxes),
            img_meta=img_meta)

        pos_inds = torch.nonzero(
            assign_result.gt_inds > 0, as_tuple=False).squeeze(-1).unique()
        neg_inds = torch.nonzero(
            assign_result.gt_inds == 0, as_tuple=False).squeeze(-1).unique()
        pos_assigned_gt_inds = assign_result.gt_inds[pos_inds] - 1
        pos_gt_bboxes = gt_bboxes[pos_assigned_gt_inds.long(), :]

        # label targets
        labels = gt_bboxes.new_full((num_bboxes, ),
                                    self.num_classes,
                                    dtype=torch.long)
        labels[pos_inds] = gt_labels[pos_assigned_gt_inds]
        label_weights = gt_bboxes.new_ones(num_bboxes)

        # bbox targets
        bbox_targets = torch.zeros_like(bbox_pred, dtype=gt_bboxes.dtype)
        bbox_weights = torch.zeros_like(bbox_pred, dtype=gt_bboxes.dtype)
        bbox_weights[pos_inds] = 1.0

        # DETR regresses normalized rotated boxes, so targets are represented
        # in normalized ``(cx, cy, w, h, angle_norm)`` format.
        pos_gt_bboxes_targets = self._normalize_rbbox(pos_gt_bboxes, img_meta,
                                                      self.angle_version)
        bbox_targets[pos_inds] = pos_gt_bboxes_targets
        return (labels, label_weights, bbox_targets, bbox_weights, pos_inds,
                neg_inds)

    def _predict_by_feat_single(self,
                                cls_score: Tensor,
                                bbox_pred: Tensor,
                                img_meta: dict,
                                rescale: bool = True) -> InstanceData:
        """Transform outputs from the last decoder layer into bbox predictions
        for each image.

        Args:
            cls_score (Tensor): Box score logits from the last decoder layer
                for each image. Shape [num_queries, cls_out_channels].
            bbox_pred (Tensor): Sigmoid outputs from the last decoder layer
                for each image, with normalized coordinate format
                ``(cx, cy, w, h, angle_norm)`` and shape [num_queries, 5].
            img_meta (dict): Image meta info.
            rescale (bool): If True, return boxes in original image
                space. Default True.

        Returns:
            :obj:`InstanceData`: Detection results of each image
            after the post process.
            Each item usually contains following keys.

                - scores (Tensor): Classification scores, has a shape
                  (num_instance, )
                - labels (Tensor): Labels of bboxes, has a shape
                  (num_instances, ).
                - bboxes (Tensor): Has a shape (num_instances, 5), with the
                  last dimension arranged as ``(cx, cy, w, h, angle)``.
        """
        assert len(cls_score) == len(bbox_pred)  # num_queries
        if self.test_cfg is None:
            self.test_cfg = dict()
        max_per_img = self.test_cfg.get('max_per_img', len(cls_score))
        score_thr = self.test_cfg.get('score_thr', 0)
        with_nms = self.test_cfg.get('nms', None)

        # exclude background
        if self.loss_cls.use_sigmoid:
            cls_score = cls_score.sigmoid()
            scores, indexes = cls_score.view(-1).topk(max_per_img)
            det_labels = indexes % self.num_classes
            bbox_index = indexes // self.num_classes
            query_inds = bbox_index
            bbox_pred = bbox_pred[bbox_index]
        else:
            scores, det_labels = F.softmax(cls_score, dim=-1)[..., :-1].max(-1)
            scores, bbox_index = scores.topk(max_per_img)
            query_inds = bbox_index
            bbox_pred = bbox_pred[bbox_index]
            det_labels = det_labels[bbox_index]

        if score_thr > 0:
            valid_mask = scores > score_thr
            scores = scores[valid_mask]
            bbox_pred = bbox_pred[valid_mask]
            det_labels = det_labels[valid_mask]
            query_inds = query_inds[valid_mask]

        bbox_pred = self._unnormalize_rbbox(bbox_pred, img_meta,
                                            self.angle_version)
        if rescale:
            assert img_meta.get('scale_factor') is not None
            bbox_pred[..., :4] /= bbox_pred[..., :4].new_tensor(
                img_meta['scale_factor']).repeat((1, 2))

        results = InstanceData()
        results.bboxes = RotatedBoxes(bbox_pred)
        results.scores = scores
        results.labels = det_labels
        results.query_inds = query_inds

        if with_nms and results.bboxes.numel() > 0:
            bboxes = get_box_tensor(results.bboxes)
            hbboxes = rbox2hbox(bboxes)
            det_bboxes, keep_idxs = batched_nms(hbboxes, results.scores,
                                                results.labels,
                                                self.test_cfg.nms)
            results = results[keep_idxs]
            results.scores = det_bboxes[:, -1]
            results = results[:max_per_img]

        return results

    def _normalize_rbbox(self,
                         bboxes: Tensor,
                         img_meta: dict,
                         angle_version: str = 'le90') -> Tensor:
        """
        Convert unnormalized rotated bounding boxes to normalized coordinates.

        Args:
            bboxes (Tensor): Unnormalized bounding boxes tensor with shape (N, 5), where N is the number of boxes,
                              and 5 represents (x, y, w, h, angle).
            img_meta (dict): Image meta data containing the height and width of the image.
            angle_version (str): The version of the angle representation, can be 'le90', 'oc', or 'le135'.
                                  Default is 'le90'.

        Returns:
            Tensor: Normalized rotated bounding boxes tensor with shape (N, 5).
        """
        img_h, img_w = img_meta['img_shape']
        factor = bboxes.new_tensor([img_w, img_h, img_w, img_h]).unsqueeze(0)

        bboxes_angle = normalize_rotated_angle(bboxes[..., 4:], angle_version)
        bboxes_xywh = bboxes[..., :4] / factor

        return torch.cat([bboxes_xywh, bboxes_angle], -1)

    def _unnormalize_rbbox(self,
                           bboxes: Tensor,
                           img_meta: dict,
                           angle_version: str = 'le90',
                           norm_angle: bool = True) -> Tensor:
        """
        Convert normalized rotated bounding boxes to unnormalized coordinates.

        Args:
            bboxes (Tensor): Normalized bounding boxes tensor with shape (N, 5), where N is the number of boxes,
                              and 5 represents (x, y, w, h, angle).
            img_meta (dict): Image meta data containing the height and width of the image.
            angle_version (str): The version of the angle representation, can be 'le90', 'oc', or 'le135'.
                                  Default is 'le90'.

        Returns:
            Tensor: Unnormalized rotated bounding boxes tensor with shape (N, 5).
        """
        img_h, img_w = img_meta['img_shape']
        factor = bboxes.new_tensor([img_w, img_h, img_w, img_h]).unsqueeze(0)

        # Scale the normalized (x, y, w, h) coordinates to obtain the actual (x, y, w, h) coordinates
        bboxes_xywh = bboxes[..., :4] * factor

        if norm_angle:
            bboxes_angle = denormalize_rotated_angle(
                bboxes[..., 4:], angle_version)
        else:
            bboxes_angle = bboxes[..., 4:]

        return torch.cat([bboxes_xywh, bboxes_angle], -1)

    def _unnormalize_batch_rbboxes(self,
                                   batch_bboxes: Tensor,
                                   batch_img_metas: list[dict],
                                   angle_version: str = 'le90',
                                   norm_angle: bool = True) -> Tensor:
        """
        Convert a batch of normalized rotated bounding boxes to unnormalized coordinates.

        Args:
            bboxes (Tensor): A batch of normalized bounding boxes, with shape (B * N, 5), where N is the number of boxes,
                            and 5 represents (x, y, w, h, angle).
            img_metas (list[dict]): A list of image meta data, each containing the height and width of the image.
            angle_version (str): The version of the angle representation, can be 'le90', 'oc', or 'le135'. Default is 'le90'.

        Returns:
            Tensor: A tensor of unnormalized rotated bounding boxes with shape (B * N, 5).
        """
        # construct factors used for rescale bboxes
        batch_bboxes, factors = self._get_batch_bbox_factors(
            batch_bboxes, batch_img_metas)
        batch_bboxes_xywh = batch_bboxes[..., :4] * factors

        if norm_angle:
            batch_bboxes_angle = denormalize_rotated_angle(
                batch_bboxes[..., 4:], angle_version)
        else:
            batch_bboxes_angle = batch_bboxes[..., 4:]

        return torch.cat([batch_bboxes_xywh, batch_bboxes_angle], -1).reshape(
            -1, 5)
