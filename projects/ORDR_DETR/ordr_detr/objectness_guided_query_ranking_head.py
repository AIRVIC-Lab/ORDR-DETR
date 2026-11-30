import copy
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from mmcv.cnn import Linear
from mmdet.models.losses import VarifocalLoss
from mmdet.models.utils import multi_apply
from mmdet.utils import ConfigType, InstanceList, OptInstanceList, reduce_mean
from mmengine.model import bias_init_with_prob, constant_init
from mmengine.structures import InstanceData
from torch import Tensor

from mmrotate.registry import MODELS, TASK_UTILS
from mmrotate.structures import RotatedBoxes

from projects.RotatedRTDETR.rotated_rtdetr.rotated_bbox_overlaps import (
    rbbox_overlaps)
from projects.RotatedRTDETR.rotated_rtdetr.rotated_rtdetr_head import (
    RotatedRTDETRHead)


@MODELS.register_module(force=True)
class OGQRRTDETRHead(RotatedRTDETRHead):

    def __init__(self,
                 loss_cls: ConfigType = dict(
                     type='mmdet.FocalLoss',
                     use_sigmoid=True,
                     gamma=2.0,
                     alpha=0.25,
                     loss_weight=2.0),
                 cls_assigner: Optional[ConfigType] = None,
                 *args,
                 **kwargs) -> None:
        if 'loss_rank' in kwargs:
            kwargs['loss_cls'] = kwargs.pop('loss_rank')

        super().__init__(*args, **kwargs)

        self.loss_rank = self.loss_cls
        self.loss_cls = MODELS.build(copy.deepcopy(loss_cls))
        assert self.loss_cls.use_sigmoid

        if cls_assigner is None and self.train_cfg is not None:
            cls_assigner = self.train_cfg.get('cls_assigner', None)
        self.cls_assigner = TASK_UTILS.build(
            cls_assigner) if cls_assigner is not None else None

    def _loss_rank_with_quality(
            self,
            rank_scores: Tensor,
            labels: Tensor,
            label_weights: Tensor,
            bboxes: Tensor,
            bboxes_gt: Tensor,
            avg_factor: float) -> Tensor:
        if isinstance(self.loss_rank, VarifocalLoss):
            target_scores = rank_scores.new_zeros(rank_scores.shape)
            bg_class_ind = rank_scores.size(1)
            pos_inds = ((labels >= 0)
                        & (labels < bg_class_ind)).nonzero().squeeze(1)
            if pos_inds.numel() > 0:
                target_scores[pos_inds, labels[pos_inds]] = rbbox_overlaps(
                    bboxes[pos_inds].detach(),
                    bboxes_gt[pos_inds],
                    is_aligned=True).to(dtype=target_scores.dtype)
            return self.loss_rank(
                rank_scores,
                target_scores,
                weight=label_weights.unsqueeze(1),
                avg_factor=avg_factor)

        return self.loss_rank(
            rank_scores,
            labels,
            label_weights,
            avg_factor=avg_factor)

    def _init_layers(self) -> None:
        fc_rank = Linear(self.embed_dims, 1)
        fc_cls = Linear(self.embed_dims, self.cls_out_channels)
        reg_branch = []
        for _ in range(self.num_reg_fcs):
            reg_branch.append(Linear(self.embed_dims, self.embed_dims))
            reg_branch.append(nn.ReLU())
        reg_branch.append(Linear(self.embed_dims, 5))
        reg_branch = nn.Sequential(*reg_branch)

        num_cls_layers = self.num_pred_layer - 1 if self.as_two_stage \
            else self.num_pred_layer
        if self.share_pred_layer:
            self.rank_branches = nn.ModuleList(
                [fc_rank for _ in range(self.num_pred_layer)])
            self.cls_branches = nn.ModuleList(
                [fc_cls for _ in range(num_cls_layers)])
            self.reg_branches = nn.ModuleList(
                [reg_branch for _ in range(self.num_pred_layer)])
        else:
            self.rank_branches = nn.ModuleList([
                copy.deepcopy(fc_rank) for _ in range(self.num_pred_layer)
            ])
            self.cls_branches = nn.ModuleList([
                copy.deepcopy(fc_cls) for _ in range(num_cls_layers)
            ])
            self.reg_branches = nn.ModuleList([
                copy.deepcopy(reg_branch) for _ in range(self.num_pred_layer)
            ])

    def init_weights(self) -> None:
        bias_init = bias_init_with_prob(0.01)
        for module in self.rank_branches:
            if hasattr(module, 'bias') and module.bias is not None:
                nn.init.constant_(module.bias, bias_init)

        for module in self.cls_branches:
            if hasattr(module, 'bias') and module.bias is not None:
                nn.init.constant_(module.bias, bias_init)

        for module in self.reg_branches:
            constant_init(module[-1], 0, bias=0)

        nn.init.constant_(self.reg_branches[0][-1].bias.data[2:4], -2.0)
        nn.init.constant_(self.reg_branches[0][-1].bias.data[4], 0.0)

        if self.as_two_stage:
            for module in self.reg_branches:
                nn.init.constant_(module[-1].bias.data[2:4], 0.0)
                nn.init.constant_(module[-1].bias.data[4], 0.0)

    def forward(
            self,
            hidden_states: List[Tensor],
            references: Tuple[List[Tensor], List[Tensor], List[Tensor]]
    ) -> Tuple[List[Tensor], List[Tensor], List[Tensor]]:
        return tuple(references)

    def loss(self,
             hidden_states: Tensor,
             references: List[Tensor],
             enc_outputs_rank: Tensor,
             enc_outputs_coord: Tensor,
             batch_data_samples,
             dn_meta: Dict[str, int]) -> Dict[str, Tensor]:
        batch_gt_instances = []
        batch_img_metas = []
        for data_sample in batch_data_samples:
            batch_img_metas.append(data_sample.metainfo)
            batch_gt_instances.append(data_sample.gt_instances)

        outs = self(hidden_states, references)
        loss_inputs = outs + (enc_outputs_rank, enc_outputs_coord,
                              batch_gt_instances, batch_img_metas, dn_meta)
        return self.loss_by_feat(*loss_inputs)

    def loss_by_feat(
        self,
        all_layers_rank_scores: List[Tensor],
        all_layers_cls_scores: List[Tensor],
        all_layers_bbox_preds: List[Tensor],
        enc_outputs_rank: Tensor,
        enc_outputs_coord: Tensor,
        batch_gt_instances: InstanceList,
        batch_img_metas: List[dict],
        dn_meta: Dict[str, int],
        batch_gt_instances_ignore: OptInstanceList = None
    ) -> Dict[str, Tensor]:
        loss_dict = dict()

        (all_layers_matching_rank_scores,
         all_layers_matching_cls_scores,
         all_layers_matching_bbox_preds,
         all_layers_denoising_rank_scores,
         all_layers_denoising_cls_scores,
         all_layers_denoising_bbox_preds) = self.split_outputs(
             all_layers_rank_scores,
             all_layers_cls_scores,
             all_layers_bbox_preds,
             dn_meta)

        losses_rank, losses_bbox, losses_iou = multi_apply(
            self._loss_rank_bbox_single,
            all_layers_matching_rank_scores,
            all_layers_matching_bbox_preds,
            batch_gt_instances=batch_gt_instances,
            batch_img_metas=batch_img_metas)

        losses_cls = [
            self._cls_loss_by_feat_single(
                cls_scores,
                bbox_preds,
                batch_gt_instances,
                batch_img_metas)
            for cls_scores, bbox_preds in zip(
                all_layers_matching_cls_scores,
                all_layers_matching_bbox_preds)
        ]

        loss_dict['loss_rank'] = losses_rank[-1]
        loss_dict['loss_bbox'] = losses_bbox[-1]
        loss_dict['loss_iou'] = losses_iou[-1]
        loss_dict['loss_cls'] = losses_cls[-1]

        for num_dec_layer, (loss_rank, loss_bbox, loss_iou,
                            loss_cls) in enumerate(
                                zip(losses_rank[:-1],
                                    losses_bbox[:-1],
                                    losses_iou[:-1],
                                    losses_cls[:-1])):
            loss_dict[f'd{num_dec_layer}.loss_rank'] = loss_rank
            loss_dict[f'd{num_dec_layer}.loss_bbox'] = loss_bbox
            loss_dict[f'd{num_dec_layer}.loss_iou'] = loss_iou
            loss_dict[f'd{num_dec_layer}.loss_cls'] = loss_cls

        if enc_outputs_rank is not None:
            enc_loss_rank, enc_loss_bbox, enc_loss_iou = \
                self._loss_rank_bbox_single(
                    enc_outputs_rank,
                    enc_outputs_coord,
                    batch_gt_instances=batch_gt_instances,
                    batch_img_metas=batch_img_metas)
            loss_dict['enc_loss_rank'] = enc_loss_rank
            loss_dict['enc_loss_bbox'] = enc_loss_bbox
            loss_dict['enc_loss_iou'] = enc_loss_iou

        if all_layers_denoising_cls_scores is not None:
            dn_losses_rank, dn_losses_cls, dn_losses_bbox, \
                dn_losses_iou = self.loss_dn(
                    all_layers_denoising_rank_scores,
                    all_layers_denoising_cls_scores,
                    all_layers_denoising_bbox_preds,
                    batch_gt_instances=batch_gt_instances,
                    batch_img_metas=batch_img_metas,
                    dn_meta=dn_meta)

            loss_dict['dn_loss_rank'] = dn_losses_rank[-1]
            loss_dict['dn_loss_cls'] = dn_losses_cls[-1]
            loss_dict['dn_loss_bbox'] = dn_losses_bbox[-1]
            loss_dict['dn_loss_iou'] = dn_losses_iou[-1]
            for num_dec_layer, (
                    loss_rank_i, loss_cls_i, loss_bbox_i,
                    loss_iou_i) in enumerate(
                        zip(dn_losses_rank[:-1],
                            dn_losses_cls[:-1],
                            dn_losses_bbox[:-1],
                            dn_losses_iou[:-1])):
                loss_dict[f'd{num_dec_layer}.dn_loss_rank'] = loss_rank_i
                loss_dict[f'd{num_dec_layer}.dn_loss_cls'] = loss_cls_i
                loss_dict[f'd{num_dec_layer}.dn_loss_bbox'] = loss_bbox_i
                loss_dict[f'd{num_dec_layer}.dn_loss_iou'] = loss_iou_i

        return loss_dict

    def _loss_rank_bbox_single(
        self,
        rank_scores: Tensor,
        bbox_preds: Tensor,
        batch_gt_instances: InstanceList,
        batch_img_metas: List[dict]
    ) -> Tuple[Tensor, Tensor, Tensor]:
        num_imgs = rank_scores.size(0)
        rank_scores_list = [rank_scores[i] for i in range(num_imgs)]
        bbox_preds_list = [bbox_preds[i] for i in range(num_imgs)]

        rank_gt_instances = copy.deepcopy(batch_gt_instances)
        for gt_instances in rank_gt_instances:
            gt_instances.labels = torch.zeros_like(gt_instances.labels)

        cls_reg_targets = self.get_targets(
            rank_scores_list,
            bbox_preds_list,
            rank_gt_instances,
            batch_img_metas)
        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         num_total_pos, _) = cls_reg_targets

        labels = torch.cat(labels_list, 0)
        label_weights = torch.cat(label_weights_list, 0)
        bbox_targets = torch.cat(bbox_targets_list, 0)
        bbox_weights = torch.cat(bbox_weights_list, 0)

        rank_scores_flat = rank_scores.reshape(-1, 1)
        binary_labels = torch.clamp(labels, max=1)

        cls_avg_factor = float(num_total_pos)
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(
                rank_scores_flat.new_tensor([cls_avg_factor]))
        cls_avg_factor = max(cls_avg_factor, 1)

        bbox_preds = bbox_preds.reshape(-1, 5)
        bboxes = self._unnormalize_batch_rbboxes(
            bbox_preds, batch_img_metas, self.angle_version)
        bboxes_gt = self._unnormalize_batch_rbboxes(
            bbox_targets, batch_img_metas, self.angle_version)

        loss_rank = self._loss_rank_with_quality(
            rank_scores_flat,
            binary_labels,
            label_weights,
            bboxes,
            bboxes_gt,
            cls_avg_factor)

        num_total_pos = loss_rank.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()

        loss_iou = self.loss_iou(
            bboxes, bboxes_gt, bbox_weights, avg_factor=num_total_pos)
        loss_bbox = self.loss_bbox(
            bbox_preds, bbox_targets, bbox_weights, avg_factor=num_total_pos)

        return loss_rank, loss_bbox, loss_iou

    def _cls_loss_by_feat_single(
        self,
        cls_scores: Tensor,
        bbox_preds: Tensor,
        batch_gt_instances: InstanceList,
        batch_img_metas: List[dict]
    ) -> Tensor:
        num_imgs = cls_scores.size(0)
        cls_scores_list = [cls_scores[i] for i in range(num_imgs)]
        bbox_preds_detached = bbox_preds.detach()
        bbox_preds_list = [bbox_preds_detached[i] for i in range(num_imgs)]

        cls_reg_targets = self.get_cls_targets(
            cls_scores_list,
            bbox_preds_list,
            batch_gt_instances,
            batch_img_metas)
        (labels_list, label_weights_list, _, _, num_total_pos,
         _) = cls_reg_targets

        labels = torch.cat(labels_list, 0)
        label_weights = torch.cat(label_weights_list, 0)

        cls_scores = cls_scores.reshape(-1, self.cls_out_channels)
        cls_avg_factor = float(num_total_pos)
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(
                cls_scores.new_tensor([cls_avg_factor]))
        cls_avg_factor = max(cls_avg_factor, 1)

        return self.loss_cls(
            cls_scores,
            labels,
            label_weights,
            avg_factor=cls_avg_factor)

    def get_cls_targets(
        self,
        cls_scores_list: List[Tensor],
        bbox_preds_list: List[Tensor],
        batch_gt_instances: InstanceList,
        batch_img_metas: List[dict]
    ) -> tuple:
        assert (len(cls_scores_list) == len(bbox_preds_list) ==
                len(batch_gt_instances))

        (labels_list, label_weights_list, bbox_targets_list,
         bbox_weights_list, pos_inds_list, neg_inds_list) = multi_apply(
             self._get_cls_targets_single,
             cls_scores_list,
             bbox_preds_list,
             batch_gt_instances,
             batch_img_metas)

        num_total_pos = sum(inds.numel() for inds in pos_inds_list)
        num_total_neg = sum(inds.numel() for inds in neg_inds_list)
        return (labels_list, label_weights_list, bbox_targets_list,
                bbox_weights_list, num_total_pos, num_total_neg)

    def _get_cls_targets_single(
        self,
        cls_score: Tensor,
        bbox_pred: Tensor,
        gt_instances,
        img_meta: dict
    ) -> tuple:
        if self.cls_assigner is None:
            raise RuntimeError(
                'cls_assigner must be configured for cls loss computation.')

        num_bboxes = bbox_pred.size(0)
        bbox_pred = self._unnormalize_rbbox(
            bbox_pred, img_meta, self.angle_version)
        gt_bboxes = gt_instances.bboxes.regularize_boxes(self.angle_version)
        gt_labels = gt_instances.labels

        assign_result = self.cls_assigner.assign(
            pred_instances=InstanceData(
                scores=cls_score, priors=bbox_pred, bboxes=bbox_pred),
            gt_instances=InstanceData(labels=gt_labels, bboxes=gt_bboxes),
            img_meta=img_meta)

        pos_inds = torch.nonzero(
            assign_result.gt_inds > 0, as_tuple=False).squeeze(-1).unique()
        neg_inds = torch.nonzero(
            assign_result.gt_inds == 0, as_tuple=False).squeeze(-1).unique()
        pos_assigned_gt_inds = assign_result.gt_inds[pos_inds] - 1
        pos_gt_bboxes = gt_bboxes[pos_assigned_gt_inds.long(), :]

        labels = gt_bboxes.new_full(
            (num_bboxes,), self.num_classes, dtype=torch.long)
        labels[pos_inds] = gt_labels[pos_assigned_gt_inds]
        label_weights = gt_bboxes.new_zeros(num_bboxes)
        if len(pos_inds) > 0:
            label_weights[pos_inds] = 1.0
        if len(neg_inds) > 0:
            label_weights[neg_inds] = 1.0

        bbox_targets = torch.zeros_like(bbox_pred, dtype=gt_bboxes.dtype)
        bbox_weights = torch.zeros_like(bbox_pred, dtype=gt_bboxes.dtype)
        bbox_weights[pos_inds] = 1.0

        pos_gt_bboxes_targets = self._normalize_rbbox(
            pos_gt_bboxes, img_meta, self.angle_version)
        bbox_targets[pos_inds] = pos_gt_bboxes_targets
        return (labels, label_weights, bbox_targets, bbox_weights, pos_inds,
                neg_inds)

    def loss_dn(
        self,
        all_layers_rank_scores: List[Tensor],
        all_layers_cls_scores: List[Tensor],
        all_layers_bbox_preds: List[Tensor],
        batch_gt_instances: InstanceList,
        batch_img_metas: List[dict],
        dn_meta: Dict[str, int]
    ) -> Tuple[List[Tensor], List[Tensor], List[Tensor], List[Tensor]]:
        return multi_apply(
            self._loss_dn_single,
            all_layers_rank_scores,
            all_layers_cls_scores,
            all_layers_bbox_preds,
            batch_gt_instances=batch_gt_instances,
            batch_img_metas=batch_img_metas,
            dn_meta=dn_meta)

    def _loss_dn_single(
        self,
        dn_rank_scores: Tensor,
        dn_cls_scores: Tensor,
        dn_bbox_preds: Tensor,
        batch_gt_instances: InstanceList,
        batch_img_metas: List[dict],
        dn_meta: Dict[str, int]
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        cls_reg_targets = self.get_dn_targets(
            batch_gt_instances, batch_img_metas, dn_meta)
        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         num_total_pos, _) = cls_reg_targets

        labels = torch.cat(labels_list, 0)
        label_weights = torch.cat(label_weights_list, 0)
        bbox_targets = torch.cat(bbox_targets_list, 0)
        bbox_weights = torch.cat(bbox_weights_list, 0)
        bg_class_ind = self.num_classes

        dn_rank_scores_flat = dn_rank_scores.reshape(-1, 1)
        dn_binary_labels = (labels == bg_class_ind).long()

        avg_factor = float(num_total_pos)
        if self.sync_cls_avg_factor:
            avg_factor = reduce_mean(
                dn_rank_scores_flat.new_tensor([avg_factor]))
        avg_factor = max(avg_factor, 1)

        dn_cls_scores_flat = dn_cls_scores.reshape(-1, self.cls_out_channels)
        loss_cls = self.loss_cls(
            dn_cls_scores_flat,
            labels,
            label_weights,
            avg_factor=avg_factor)

        bbox_preds = dn_bbox_preds.reshape(-1, 5)
        bboxes = self._unnormalize_batch_rbboxes(
            bbox_preds, batch_img_metas, self.angle_version)
        bboxes_gt = self._unnormalize_batch_rbboxes(
            bbox_targets, batch_img_metas, self.angle_version)

        loss_rank = self._loss_rank_with_quality(
            dn_rank_scores_flat,
            dn_binary_labels,
            label_weights,
            bboxes,
            bboxes_gt,
            avg_factor)

        num_total_pos = loss_rank.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()

        loss_iou = self.loss_iou(
            bboxes, bboxes_gt, bbox_weights, avg_factor=num_total_pos)
        loss_bbox = self.loss_bbox(
            bbox_preds, bbox_targets, bbox_weights, avg_factor=num_total_pos)

        return loss_rank, loss_cls, loss_bbox, loss_iou

    @staticmethod
    def split_outputs(
        all_layers_rank_scores: List[Tensor],
        all_layers_cls_scores: List[Tensor],
        all_layers_bbox_preds: List[Tensor],
        dn_meta: Dict[str, int]
    ) -> Tuple[List[Tensor], ...]:
        if dn_meta is not None:
            num_denoising_queries = dn_meta['num_denoising_queries']
            all_layers_denoising_rank_scores = [
                output[:, :num_denoising_queries]
                for output in all_layers_rank_scores
            ]
            all_layers_denoising_cls_scores = [
                output[:, :num_denoising_queries]
                for output in all_layers_cls_scores
            ]
            all_layers_denoising_bbox_preds = [
                output[:, :num_denoising_queries]
                for output in all_layers_bbox_preds
            ]

            all_layers_matching_rank_scores = [
                output[:, num_denoising_queries:]
                for output in all_layers_rank_scores
            ]
            all_layers_matching_cls_scores = [
                output[:, num_denoising_queries:]
                for output in all_layers_cls_scores
            ]
            all_layers_matching_bbox_preds = [
                output[:, num_denoising_queries:]
                for output in all_layers_bbox_preds
            ]
        else:
            all_layers_denoising_rank_scores = None
            all_layers_denoising_cls_scores = None
            all_layers_denoising_bbox_preds = None
            all_layers_matching_rank_scores = all_layers_rank_scores
            all_layers_matching_cls_scores = all_layers_cls_scores
            all_layers_matching_bbox_preds = all_layers_bbox_preds

        return (all_layers_matching_rank_scores,
                all_layers_matching_cls_scores,
                all_layers_matching_bbox_preds,
                all_layers_denoising_rank_scores,
                all_layers_denoising_cls_scores,
                all_layers_denoising_bbox_preds)

    def predict_by_feat(
        self,
        all_layers_rank_scores: List[Tensor],
        all_layers_cls_scores: List[Tensor],
        all_layers_bbox_preds: List[Tensor],
        batch_img_metas: List[dict],
        rescale: bool = False
    ) -> InstanceList:
        rank_scores = all_layers_rank_scores[-1]
        cls_scores = all_layers_cls_scores[-1]
        bbox_preds = all_layers_bbox_preds[-1]

        result_list = []
        for img_id in range(len(batch_img_metas)):
            results = self._predict_by_feat_single(
                rank_scores[img_id],
                bbox_preds[img_id],
                cls_scores[img_id],
                batch_img_metas[img_id],
                rescale)
            result_list.append(results)

        return result_list

    def _predict_by_feat_single(self,
                                rank_score: Tensor,
                                bbox_pred: Tensor,
                                cls_score: Tensor,
                                img_meta: dict,
                                rescale: bool = True):
        assert len(rank_score) == len(bbox_pred)
        if self.test_cfg is None:
            self.test_cfg = dict()
        max_per_img = self.test_cfg.get('max_per_img', len(rank_score))
        score_thr = self.test_cfg.get('score_thr', 0)

        fused_probs = (rank_score.sigmoid() * cls_score.sigmoid()).sqrt()
        scores, indexes = fused_probs.view(-1).topk(max_per_img)
        det_labels = indexes % self.num_classes
        bbox_index = indexes // self.num_classes

        if score_thr > 0:
            valid_mask = scores > score_thr
            scores = scores[valid_mask]
            bbox_index = bbox_index[valid_mask]
            det_labels = det_labels[valid_mask]
        bbox_pred = bbox_pred[bbox_index]

        bbox_pred = self._unnormalize_rbbox(
            bbox_pred, img_meta, self.angle_version)

        if rescale:
            assert img_meta.get('scale_factor') is not None
            bbox_pred[..., :4] /= bbox_pred[..., :4].new_tensor(
                img_meta['scale_factor']).repeat((1, 2))

        results = InstanceData()
        results.bboxes = RotatedBoxes(bbox_pred)
        results.scores = scores
        results.labels = det_labels
        return results
