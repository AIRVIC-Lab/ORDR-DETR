# Copyright (c) OpenMMLab. All rights reserved.
import copy
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from mmcv.cnn import Linear
from mmdet.models.dense_heads import DINOHead, DeformableDETRHead
from mmdet.models.losses import QualityFocalLoss, VarifocalLoss
from mmdet.utils import InstanceList, OptInstanceList, reduce_mean
from mmengine.model import bias_init_with_prob, constant_init
from mmengine.structures import InstanceData
from torch import Tensor

from mmrotate.registry import MODELS

from .rotated_bbox_overlaps import rbbox_overlaps
from .rotated_detr_head import RotatedDETRHead


@MODELS.register_module(force=True)
class RotatedRTDETRHead(DINOHead, RotatedDETRHead):
    r"""Head of the DETRs Beat YOLOs on Real-time Object Detection

    Code is modified from the `official github repo
    <https://github.com/lyuwenyu/RT-DETR>`_.

    More details can be found in the `paper
    <https://arxiv.org/abs/2304.08069>`_ .
    """

    def _init_layers(self) -> None:
        """Initialize classification and five-dimensional box branches."""
        fc_cls = Linear(self.embed_dims, self.cls_out_channels)
        reg_branch = []
        for _ in range(self.num_reg_fcs):
            reg_branch.append(Linear(self.embed_dims, self.embed_dims))
            reg_branch.append(nn.ReLU())
        reg_branch.append(Linear(self.embed_dims, 5))
        reg_branch = nn.Sequential(*reg_branch)

        if self.share_pred_layer:
            self.cls_branches = nn.ModuleList(
                [fc_cls for _ in range(self.num_pred_layer)])
            self.reg_branches = nn.ModuleList(
                [reg_branch for _ in range(self.num_pred_layer)])
        else:
            self.cls_branches = nn.ModuleList(
                [copy.deepcopy(fc_cls) for _ in range(self.num_pred_layer)])
            self.reg_branches = nn.ModuleList([
                copy.deepcopy(reg_branch) for _ in range(self.num_pred_layer)
            ])

    def init_weights(self) -> None:
        """Initialize weights of the rotated RT-DETR head."""
        if self.loss_cls.use_sigmoid:
            bias_init = bias_init_with_prob(0.01)
            for m in self.cls_branches:
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias, bias_init)
        for m in self.reg_branches:
            constant_init(m[-1], 0, bias=0)
        nn.init.constant_(self.reg_branches[0][-1].bias.data[2:4], -2.0)
        nn.init.constant_(self.reg_branches[0][-1].bias.data[4], 0.0)
        if self.as_two_stage:
            for m in self.reg_branches:
                nn.init.constant_(m[-1].bias.data[2:4], 0.0)
                nn.init.constant_(m[-1].bias.data[4], 0.0)

    def forward(
            self, hidden_states: List[Tensor],
            references: Tuple[List[Tensor],
                              List[Tensor]]) -> Tuple[List[Tensor],
                                                      List[Tensor]]:
        """Forward function.

        Args:
            hidden_states (list[Tensor]): Hidden states output from each
                decoder layer. Each tensor has shape (bs, num_queries, dim).
            references (tuple[list[Tensor], list[Tensor]]): Precomputed
                classification scores and box predictions from the decoder.

        Returns:
            tuple[list[Tensor], list[Tensor]]: Classification scores and box
            predictions for all decoder layers.
        """
        return tuple(references)

    def loss_by_feat(
            self,
            all_layers_cls_scores: Tensor,
            all_layers_bbox_preds: Tensor,
            enc_cls_scores: Tensor,
            enc_bbox_preds: Tensor,
            batch_gt_instances: InstanceList,
            batch_img_metas: List[dict],
            dn_meta: Dict[str, int],
            batch_gt_instances_ignore: OptInstanceList = None
    ) -> Dict[str, Tensor]:
        """Calculate matching, encoder, and denoising losses."""
        (all_layers_matching_cls_scores, all_layers_matching_bbox_preds,
         all_layers_denoising_cls_scores, all_layers_denoising_bbox_preds) = \
            self.split_outputs(all_layers_cls_scores, all_layers_bbox_preds,
                               dn_meta)

        loss_dict = super(DeformableDETRHead, self).loss_by_feat(
            all_layers_matching_cls_scores, all_layers_matching_bbox_preds,
            batch_gt_instances, batch_img_metas, batch_gt_instances_ignore)

        if enc_cls_scores is not None:
            enc_loss_cls, enc_losses_bbox, enc_losses_iou = \
                self.loss_by_feat_single(
                    enc_cls_scores,
                    enc_bbox_preds,
                    batch_gt_instances=batch_gt_instances,
                    batch_img_metas=batch_img_metas)
            loss_dict['enc_loss_cls'] = enc_loss_cls
            loss_dict['enc_loss_bbox'] = enc_losses_bbox
            loss_dict['enc_loss_iou'] = enc_losses_iou

        if all_layers_denoising_cls_scores is not None:
            dn_losses_cls, dn_losses_bbox, dn_losses_iou = self.loss_dn(
                all_layers_denoising_cls_scores,
                all_layers_denoising_bbox_preds,
                batch_gt_instances=batch_gt_instances,
                batch_img_metas=batch_img_metas,
                dn_meta=dn_meta)
            loss_dict['dn_loss_cls'] = dn_losses_cls[-1]
            loss_dict['dn_loss_bbox'] = dn_losses_bbox[-1]
            loss_dict['dn_loss_iou'] = dn_losses_iou[-1]
            for num_dec_layer, (loss_cls_i, loss_bbox_i, loss_iou_i) in \
                    enumerate(zip(dn_losses_cls[:-1], dn_losses_bbox[:-1],
                                  dn_losses_iou[:-1])):
                loss_dict[f'd{num_dec_layer}.dn_loss_cls'] = loss_cls_i
                loss_dict[f'd{num_dec_layer}.dn_loss_bbox'] = loss_bbox_i
                loss_dict[f'd{num_dec_layer}.dn_loss_iou'] = loss_iou_i
        return loss_dict

    @staticmethod
    def split_outputs(all_layers_cls_scores: List[Tensor],
                      all_layers_bbox_preds: List[Tensor],
                      dn_meta: Dict[str, int]) -> Tuple[List[Tensor]]:
        """Split outputs of the denoising part and the matching part."""
        if dn_meta is not None:
            num_denoising_queries = dn_meta['num_denoising_queries']
            all_layers_denoising_cls_scores = \
                [o[:, :num_denoising_queries] for o in all_layers_cls_scores]
            all_layers_denoising_bbox_preds = \
                [o[:, :num_denoising_queries] for o in all_layers_bbox_preds]
            all_layers_matching_cls_scores = \
                [o[:, num_denoising_queries:] for o in all_layers_cls_scores]
            all_layers_matching_bbox_preds = \
                [o[:, num_denoising_queries:] for o in all_layers_bbox_preds]
        else:
            all_layers_denoising_cls_scores = None
            all_layers_denoising_bbox_preds = None
            all_layers_matching_cls_scores = all_layers_cls_scores
            all_layers_matching_bbox_preds = all_layers_bbox_preds
        return (all_layers_matching_cls_scores, all_layers_matching_bbox_preds,
                all_layers_denoising_cls_scores,
                all_layers_denoising_bbox_preds)

    def _build_quality_targets(self, cls_scores: Tensor, labels: Tensor,
                               bbox_preds: Tensor, bbox_targets: Tensor,
                               batch_img_metas: List[dict]
                               ) -> Tuple[Tensor, Tensor]:
        """Build IoU-aware classification targets for rotated boxes."""
        bg_class_ind = self.num_classes
        pos_inds = ((labels >= 0)
                    & (labels < bg_class_ind)).nonzero().squeeze(1)
        pos_ious = cls_scores.new_zeros(pos_inds.numel())
        if pos_inds.numel() > 0:
            decode_bbox_targets = self._unnormalize_batch_rbboxes(
                bbox_targets, batch_img_metas, self.angle_version)
            decode_bbox_preds = self._unnormalize_batch_rbboxes(
                bbox_preds, batch_img_metas, self.angle_version)
            pos_ious = rbbox_overlaps(
                decode_bbox_preds[pos_inds].detach(),
                decode_bbox_targets[pos_inds],
                is_aligned=True).to(dtype=cls_scores.dtype)
        return pos_inds, pos_ious

    def _loss_cls_single(self, cls_scores: Tensor, labels: Tensor,
                         label_weights: Tensor, bbox_preds: Tensor,
                         bbox_targets: Tensor,
                         batch_img_metas: List[dict],
                         cls_avg_factor: Tensor) -> Tensor:
        if len(cls_scores) == 0:
            return torch.zeros(
                1, dtype=cls_scores.dtype, device=cls_scores.device)

        pos_inds, pos_ious = self._build_quality_targets(
            cls_scores, labels, bbox_preds, bbox_targets, batch_img_metas)

        if isinstance(self.loss_cls, QualityFocalLoss):
            scores = label_weights.new_zeros(labels.shape)
            if pos_inds.numel() > 0:
                scores[pos_inds] = pos_ious
            return self.loss_cls(
                cls_scores,
                (labels, scores),
                weight=label_weights,
                avg_factor=cls_avg_factor)

        if isinstance(self.loss_cls, VarifocalLoss):
            target_scores = cls_scores.new_zeros(cls_scores.shape)
            if pos_inds.numel() > 0:
                target_scores[pos_inds, labels[pos_inds]] = pos_ious
            return self.loss_cls(
                cls_scores,
                target_scores,
                weight=label_weights.unsqueeze(1),
                avg_factor=cls_avg_factor)

        return self.loss_cls(
            cls_scores, labels, label_weights, avg_factor=cls_avg_factor)

    def loss_by_feat_single(self, cls_scores: Tensor, bbox_preds: Tensor,
                            batch_gt_instances: InstanceList,
                            batch_img_metas: List[dict]) -> Tuple[Tensor]:
        """Loss function for outputs from a single decoder layer of a single
        feature level.

        Args:
            cls_scores (Tensor): Box score logits from a single decoder layer
                for all images, has shape (bs, num_queries, cls_out_channels).
            bbox_preds (Tensor): Sigmoid outputs from a single decoder layer
                for all images, with normalized coordinate format
                ``(cx, cy, w, h, angle_norm)`` and has shape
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
        cls_avg_factor = \
            num_total_pos * 1.0 + num_total_neg * self.bg_cls_weight
        cls_avg_factor = self._build_avg_factor_tensor(
            cls_avg_factor, cls_scores, sync=self.sync_cls_avg_factor)

        bbox_preds = bbox_preds.reshape(-1, 5)
        loss_cls = self._loss_cls_single(cls_scores, labels, label_weights,
                                         bbox_preds, bbox_targets,
                                         batch_img_metas, cls_avg_factor)

        # Compute the average number of gt boxes across all gpus, for
        # normalization purposes
        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()

        # DETR regresses normalized rotated boxes, so we re-scale them to the
        # image space before calculating IoU loss.
        bboxes = self._unnormalize_batch_rbboxes(bbox_preds, batch_img_metas,
                                                 self.angle_version)
        bboxes_gt = self._unnormalize_batch_rbboxes(bbox_targets,
                                                    batch_img_metas,
                                                    self.angle_version)

        # regression IoU loss, defaultly GIoU loss
        loss_iou = self.loss_iou(
            bboxes, bboxes_gt, bbox_weights, avg_factor=num_total_pos)
        # regression L1 loss
        loss_bbox = self.loss_bbox(
            bbox_preds, bbox_targets, bbox_weights, avg_factor=num_total_pos)
        return loss_cls, loss_bbox, loss_iou

    def _get_dn_targets_single(self, gt_instances: InstanceData,
                               img_meta: dict,
                               dn_meta: Dict[str, int]) -> tuple:
        """Build five-dimensional rotated-box denoising targets."""
        gt_bboxes = gt_instances.bboxes.regularize_boxes(self.angle_version)
        gt_labels = gt_instances.labels
        num_groups = dn_meta['num_denoising_groups']
        num_denoising_queries = dn_meta['num_denoising_queries']
        num_queries_each_group = int(num_denoising_queries / num_groups)
        device = gt_bboxes.device

        if len(gt_labels) > 0:
            t = torch.arange(len(gt_labels), dtype=torch.long, device=device)
            t = t.unsqueeze(0).repeat(num_groups, 1)
            pos_assigned_gt_inds = t.flatten()
            pos_inds = torch.arange(
                num_groups, dtype=torch.long, device=device)
            pos_inds = pos_inds.unsqueeze(1) * num_queries_each_group + t
            pos_inds = pos_inds.flatten()
        else:
            pos_inds = pos_assigned_gt_inds = \
                gt_bboxes.new_tensor([], dtype=torch.long)

        neg_inds = pos_inds + num_queries_each_group // 2

        labels = gt_bboxes.new_full((num_denoising_queries, ),
                                    self.num_classes,
                                    dtype=torch.long)
        labels[pos_inds] = gt_labels[pos_assigned_gt_inds]
        label_weights = gt_bboxes.new_ones(num_denoising_queries)

        bbox_targets = torch.zeros(num_denoising_queries, 5, device=device)
        bbox_weights = torch.zeros(num_denoising_queries, 5, device=device)
        bbox_weights[pos_inds] = 1.0
        gt_bboxes_targets = self._normalize_rbbox(gt_bboxes, img_meta,
                                                  self.angle_version)
        bbox_targets[pos_inds] = gt_bboxes_targets.repeat([num_groups, 1])

        return (labels, label_weights, bbox_targets, bbox_weights, pos_inds,
                neg_inds)

    def _loss_dn_single(self, dn_cls_scores: Tensor, dn_bbox_preds: Tensor,
                        batch_gt_instances: InstanceList,
                        batch_img_metas: List[dict],
                        dn_meta: Dict[str, int]) -> Tuple[Tensor]:
        """Denoising loss for outputs from a single decoder layer.

        Args:
            dn_cls_scores (Tensor): Classification scores of a single decoder
                layer in denoising part, has shape (bs, num_denoising_queries,
                cls_out_channels).
            dn_bbox_preds (Tensor): Regression outputs of a single decoder
                layer in denoising part. Each is a 5D-tensor with normalized
                coordinate format ``(cx, cy, w, h, angle_norm)`` and has
                shape (bs, num_denoising_queries, 5).
            batch_gt_instances (list[:obj:`InstanceData`]): Batch of
                gt_instance. It usually includes ``bboxes`` and ``labels``
                attributes.
            batch_img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.
            dn_meta (Dict[str, int]): The dictionary saves information about
              group collation, including 'num_denoising_queries' and
              'num_denoising_groups'. It will be used for split outputs of
              denoising and matching parts and loss calculation.

        Returns:
            Tuple[Tensor]: A tuple including `loss_cls`, `loss_box` and
            `loss_iou`.
        """
        cls_reg_targets = self.get_dn_targets(batch_gt_instances,
                                              batch_img_metas, dn_meta)
        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         num_total_pos, num_total_neg) = cls_reg_targets
        labels = torch.cat(labels_list, 0)
        label_weights = torch.cat(label_weights_list, 0)
        bbox_targets = torch.cat(bbox_targets_list, 0)
        bbox_weights = torch.cat(bbox_weights_list, 0)

        # classification loss
        cls_scores = dn_cls_scores.reshape(-1, self.cls_out_channels)
        # construct weighted avg_factor to match with the official DETR repo
        cls_avg_factor = \
            num_total_pos * 1.0 + num_total_neg * self.bg_cls_weight
        cls_avg_factor = self._build_avg_factor_tensor(
            cls_avg_factor, cls_scores, sync=self.sync_cls_avg_factor)

        bbox_preds = dn_bbox_preds.reshape(-1, 5)
        loss_cls = self._loss_cls_single(cls_scores, labels, label_weights,
                                         bbox_preds, bbox_targets,
                                         batch_img_metas, cls_avg_factor)

        # Compute the average number of gt boxes across all gpus, for
        # normalization purposes
        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()

        # DETR regresses normalized rotated boxes, so we re-scale them to the
        # image space before calculating IoU loss.
        bboxes = self._unnormalize_batch_rbboxes(bbox_preds, batch_img_metas,
                                                 self.angle_version)
        bboxes_gt = self._unnormalize_batch_rbboxes(bbox_targets,
                                                    batch_img_metas,
                                                    self.angle_version)

        # regression IoU loss, defaultly GIoU loss
        loss_iou = self.loss_iou(
            bboxes, bboxes_gt, bbox_weights, avg_factor=num_total_pos)
        # regression L1 loss
        loss_bbox = self.loss_bbox(
            bbox_preds, bbox_targets, bbox_weights, avg_factor=num_total_pos)
        return loss_cls, loss_bbox, loss_iou
