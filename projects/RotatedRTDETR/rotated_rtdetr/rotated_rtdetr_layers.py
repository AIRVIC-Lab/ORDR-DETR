# Copyright (c) OpenMMLab. All rights reserved.
import math
from typing import List, Optional, Tuple

import torch
from mmcv.cnn import build_norm_layer
from mmcv.cnn.bricks.transformer import FFN, MultiheadAttention
from mmengine.model import ModuleList
from mmdet.models.layers.transformer import inverse_sigmoid
from mmdet.models.layers.transformer.deformable_detr_layers import (
    DeformableDetrTransformerDecoderLayer)
from mmdet.models.layers.transformer.detr_layers import DetrTransformerDecoder
from mmdet.models.layers.transformer.dino_layers import CdnQueryGenerator
from mmdet.models.layers.transformer.utils import MLP, coordinate_to_encoding
from mmdet.structures import SampleList
from mmdet.structures.bbox import (
    bbox_cxcywh_to_xyxy, bbox_xyxy_to_cxcywh)
from mmrotate.registry import MODELS
from mmrotate.structures.bbox.transforms import norm_angle
from torch import Tensor, nn

from .rotated_multi_scale_deform_attn import (
    RotatedMultiScaleDeformableAttention)



def normalize_rotated_angle(angle, angle_version: str):
    if angle_version == 'oc':
        return (angle + math.pi / 2) / (math.pi / 2)
    if angle_version == 'le90':
        return (angle / math.pi) + 0.5
    if angle_version == 'le135':
        return (angle / math.pi) + 0.25
    raise ValueError(f'Unknown angle_version: {angle_version}')


def denormalize_rotated_angle(normalized_angle, angle_version: str):
    if angle_version == 'oc':
        return normalized_angle * math.pi / 2 - math.pi / 2
    if angle_version == 'le90':
        return (normalized_angle - 0.5) * math.pi
    if angle_version == 'le135':
        return (normalized_angle - 0.25) * math.pi
    raise ValueError(f'Unknown angle_version: {angle_version}')

class RotatedDeformableDetrTransformerDecoderLayer(
        DeformableDetrTransformerDecoderLayer):
    """Decoder layer of Deformable DETR."""

    def _init_layers(self) -> None:
        """Initialize self_attn, cross-attn, ffn, and norms."""
        self.self_attn = MultiheadAttention(**self.self_attn_cfg)
        self.cross_attn = RotatedMultiScaleDeformableAttention(
            **self.cross_attn_cfg)
        self.embed_dims = self.self_attn.embed_dims
        self.ffn = FFN(**self.ffn_cfg)
        norms_list = [
            build_norm_layer(self.norm_cfg, self.embed_dims)[1]
            for _ in range(3)
        ]
        self.norms = ModuleList(norms_list)

    def forward(self,
                query: Tensor,
                key: Tensor = None,
                value: Tensor = None,
                query_pos: Tensor = None,
                self_query_pos: Tensor = None,
                cross_query_pos: Tensor = None,
                key_pos: Tensor = None,
                self_attn_mask: Tensor = None,
                cross_attn_mask: Tensor = None,
                key_padding_mask: Tensor = None,
                **kwargs) -> Tensor:
        """
        Args:
            query (Tensor): The input query, has shape (bs, num_queries, dim).
            key (Tensor, optional): The input key, has shape (bs, num_keys,
                dim). If `None`, the `query` will be used. Defaults to `None`.
            value (Tensor, optional): The input value, has the same shape as
                `key`, as in `nn.MultiheadAttention.forward`. If `None`, the
                `key` will be used. Defaults to `None`.
            query_pos (Tensor, optional): The positional encoding for `query`,
                has the same shape as `query`. If not `None`, it will be added
                to `query` before forward function. Defaults to `None`.
            key_pos (Tensor, optional): The positional encoding for `key`, has
                the same shape as `key`. If not `None`, it will be added to
                `key` before forward function. If None, and `query_pos` has the
                same shape as `key`, then `query_pos` will be used for
                `key_pos`. Defaults to None.
            self_attn_mask (Tensor, optional): ByteTensor mask, has shape
                (num_queries, num_keys), as in `nn.MultiheadAttention.forward`.
                Defaults to None.
            cross_attn_mask (Tensor, optional): ByteTensor mask, has shape
                (num_queries, num_keys), as in `nn.MultiheadAttention.forward`.
                Defaults to None.
            key_padding_mask (Tensor, optional): The `key_padding_mask` of
                `self_attn` input. ByteTensor, has shape (bs, num_value).
                Defaults to None.

        Returns:
            Tensor: forwarded results, has shape (bs, num_queries, dim).
        """
        if self_query_pos is None:
            self_query_pos = query_pos
        if cross_query_pos is None:
            cross_query_pos = query_pos

        query = self.self_attn(
            query=query,
            key=query,
            value=query,
            query_pos=self_query_pos,
            key_pos=self_query_pos,
            attn_mask=self_attn_mask,
            **kwargs)
        query = self.norms[0](query)
        query = self.cross_attn(
            query=query,
            key=key,
            value=value,
            query_pos=cross_query_pos,
            key_pos=key_pos,
            attn_mask=cross_attn_mask,
            key_padding_mask=key_padding_mask,
            **kwargs)
        query = self.norms[1](query)
        query = self.ffn(query)
        query = self.norms[2](query)
        return query

class RotatedDeformableDetrTransformerDecoder(DetrTransformerDecoder):
    """Transformer Decoder of Deformable DETR."""

    def __init__(self,
                 rotate_deform_attn: bool = False,
                 angle_version: str = 'le90',
                 *args,
                 **kwargs) -> None:
        self.rotate_deform_attn = rotate_deform_attn
        self.angle_version = angle_version
        super().__init__(*args, **kwargs)

    def _init_layers(self) -> None:
        """Initialize decoder layers."""
        if self.rotate_deform_attn:
            self.layers = ModuleList([
                RotatedDeformableDetrTransformerDecoderLayer(**self.layer_cfg)
                for _ in range(self.num_layers)
            ])
        else:
            self.layers = ModuleList([
                DeformableDetrTransformerDecoderLayer(**self.layer_cfg)
                for _ in range(self.num_layers)
            ])
        self.embed_dims = self.layers[0].embed_dims
        if self.post_norm_cfg is not None:
            raise ValueError('There is not post_norm in '
                             f'{self._get_name()}')

    def _denormalize_angles(self, normalized_angles: Tensor) -> Tensor:
        """Denormalize angles from [0, 1] to real angle range.

        Args:
            normalized_angles: Normalized angles in range [0, 1].

        Returns:
            Real angles in radians.
        """
        return denormalize_rotated_angle(normalized_angles,
                                          self.angle_version)

    def _get_reference_points_input(self, reference_points: Tensor,
                                    valid_ratios: Tensor) -> Tensor:
        """Build per-level decoder references for deformable attention."""
        if reference_points.shape[-1] == 5:
            reference_points_xywh = reference_points[..., :4]
            return reference_points_xywh[:, :, None] * torch.cat(
                [valid_ratios, valid_ratios], -1)[:, None]

        assert reference_points.shape[-1] == 2
        return reference_points[:, :, None] * valid_ratios[:, None]

    def _canonicalize_rotated_attn_reference(
            self, reference_points_input: Tensor, reference_angle_input: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """Fold rotated references into the attention canonical frame."""
        positive_mask = reference_angle_input > math.pi / 4
        negative_mask = reference_angle_input < -math.pi / 4
        swap_mask = (positive_mask | negative_mask).unsqueeze(-1)
        swapped_points = torch.cat((reference_points_input[..., :2],
                                    reference_points_input[..., 3:4],
                                    reference_points_input[..., 2:3]),
                                   dim=-1)
        canonical_points = torch.where(swap_mask, swapped_points,
                                       reference_points_input).contiguous()
        canonical_angles = (
            (reference_angle_input + math.pi / 4 -
             reference_angle_input * 1e-10) % (math.pi / 2) - math.pi / 4 +
            reference_angle_input * 1e-10)
        return canonical_points, canonical_angles

    def _prepare_rotated_attn_inputs(
            self, reference_points: Tensor, reference_points_input: Tensor
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """Prepare canonicalized references and angles for rotated attention."""
        if not self.rotate_deform_attn:
            return reference_points_input, None

        reference_angles_normalized = reference_points[..., -1]
        reference_angle_input = self._denormalize_angles(
            reference_angles_normalized)[:, :, None]
        return self._canonicalize_rotated_attn_reference(
            reference_points_input, reference_angle_input)

    def forward(self,
                query: Tensor,
                query_pos: Tensor,
                value: Tensor,
                key_padding_mask: Tensor,
                reference_points: Tensor,
                spatial_shapes: Tensor,
                level_start_index: Tensor,
                valid_ratios: Tensor,
                cross_query_pos: Optional[Tensor] = None,
                reg_branches: Optional[nn.Module] = None,
                **kwargs) -> Tuple[Tensor]:
        """Forward function of Transformer decoder.

        Args:
            query (Tensor): The input queries, has shape (bs, num_queries,
                dim).
            query_pos (Tensor): The input positional query, has shape
                (bs, num_queries, dim). It will be added to `query` before
                forward function.
            value (Tensor): The input values, has shape (bs, num_value, dim).
            key_padding_mask (Tensor): The `key_padding_mask` of `cross_attn`
                input. ByteTensor, has shape (bs, num_value).
            reference_points (Tensor): The initial reference, has shape
                (bs, num_queries, 5) with the last dimension arranged as
                ``(cx, cy, w, h, angle_norm)`` when `as_two_stage` is `True`,
                otherwise has shape (bs, num_queries, 2) with the last
                dimension arranged as (cx, cy).
            spatial_shapes (Tensor): Spatial shapes of features in all levels,
                has shape (num_levels, 2), last dimension represents (h, w).
            level_start_index (Tensor): The start index of each level.
                A tensor has shape (num_levels, ) and can be represented
                as [0, h_0*w_0, h_0*w_0+h_1*w_1, ...].
            valid_ratios (Tensor): The ratios of the valid width and the valid
                height relative to the width and the height of features in all
                levels, has shape (bs, num_levels, 2).
            reg_branches: (obj:`nn.ModuleList`, optional): Used for refining
                the regression results. Only would be passed when
                `with_box_refine` is `True`, otherwise would be `None`.

        Returns:
            tuple[Tensor]: Outputs of Deformable Transformer Decoder.

            - output (Tensor): Output embeddings of the last decoder, has
              shape (num_queries, bs, embed_dims) when `return_intermediate`
              is `False`. Otherwise, Intermediate output embeddings of all
              decoder layers, has shape (num_decoder_layers, num_queries, bs,
              embed_dims).
            - reference_points (Tensor): The reference of the last decoder
              layer, has shape (bs, num_queries, 5) when
              `return_intermediate` is `False`. Otherwise, Intermediate
              references of all decoder layers, has shape
              (num_decoder_layers, bs, num_queries, 5). The coordinates are
              arranged as ``(cx, cy, w, h, angle_norm)``.
        """
        output = query
        intermediate = []
        intermediate_reference_points = []
        for layer_id, layer in enumerate(self.layers):
            reference_points_input = self._get_reference_points_input(
                reference_points, valid_ratios)
            reference_points_input, reference_angle_input = \
                self._prepare_rotated_attn_inputs(reference_points,
                                                  reference_points_input)
            if reference_angle_input is not None:
                kwargs['reference_angles'] = reference_angle_input

            output = layer(
                output,
                query_pos=query_pos,
                cross_query_pos=cross_query_pos,
                value=value,
                key_padding_mask=key_padding_mask,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                valid_ratios=valid_ratios,
                reference_points=reference_points_input,
                **kwargs)

            if reg_branches is not None:
                tmp_reg_preds = reg_branches[layer_id](output)
                if reference_points.shape[-1] == 5:
                    new_reference_points = tmp_reg_preds + \
                        inverse_sigmoid(reference_points)
                    new_reference_points = new_reference_points.sigmoid()
                else:
                    assert reference_points.shape[-1] == 2
                    new_reference_points = tmp_reg_preds
                    new_reference_points[..., :2] = tmp_reg_preds[
                        ..., :2] + inverse_sigmoid(reference_points)
                    new_reference_points = new_reference_points.sigmoid()
                reference_points = new_reference_points.detach()

            if self.return_intermediate:
                intermediate.append(output)
                intermediate_reference_points.append(reference_points)

        if self.return_intermediate:
            return torch.stack(intermediate), torch.stack(
                intermediate_reference_points)

        return output, reference_points

class RotatedDinoTransformerDecoder(RotatedDeformableDetrTransformerDecoder):
    """Transformer decoder of DINO."""

    def __init__(self,
                 canonicalize_cross_query_pos: bool = True,
                 *args,
                 **kwargs) -> None:
        self.canonicalize_cross_query_pos = canonicalize_cross_query_pos
        super().__init__(*args, **kwargs)

    def _init_layers(self) -> None:
        """Initialize decoder layers."""
        super()._init_layers()
        self.ref_point_head = MLP(self.embed_dims * 2, self.embed_dims,
                                  self.embed_dims, 2)
        self.norm = nn.LayerNorm(self.embed_dims)

    def forward(self, query: Tensor, value: Tensor, key_padding_mask: Tensor,
                self_attn_mask: Tensor, reference_points: Tensor,
                spatial_shapes: Tensor, level_start_index: Tensor,
                valid_ratios: Tensor, reg_branches: nn.ModuleList,
                **kwargs) -> Tuple[Tensor]:
        """Forward function of Transformer decoder.

        Args:
            query (Tensor): The input query, has shape (num_queries, bs, dim).
            value (Tensor): The input values, has shape (num_value, bs, dim).
            key_padding_mask (Tensor): The `key_padding_mask` of `self_attn`
                input. ByteTensor, has shape (num_queries, bs).
            self_attn_mask (Tensor): The attention mask to prevent information
                leakage from different denoising groups and matching parts, has
                shape (num_queries_total, num_queries_total). It is `None` when
                `self.training` is `False`.
            reference_points (Tensor): The initial reference, has shape
                (bs, num_queries, 5) with the last dimension arranged as
                ``(cx, cy, w, h, angle_norm)``.
            spatial_shapes (Tensor): Spatial shapes of features in all levels,
                has shape (num_levels, 2), last dimension represents (h, w).
            level_start_index (Tensor): The start index of each level.
                A tensor has shape (num_levels, ) and can be represented
                as [0, h_0*w_0, h_0*w_0+h_1*w_1, ...].
            valid_ratios (Tensor): The ratios of the valid width and the valid
                height relative to the width and the height of features in all
                levels, has shape (bs, num_levels, 2).
            reg_branches: (obj:`nn.ModuleList`): Used for refining the
                regression results.

        Returns:
            tuple[Tensor]: Output queries and references of Transformer
                decoder

            - query (Tensor): Output embeddings of the last decoder, has
              shape (num_queries, bs, embed_dims) when `return_intermediate`
              is `False`. Otherwise, Intermediate output embeddings of all
              decoder layers, has shape (num_decoder_layers, num_queries, bs,
              embed_dims).
            - reference_points (Tensor): The reference of the last decoder
              layer, has shape (bs, num_queries, 5) when
              `return_intermediate` is `False`. Otherwise, Intermediate
              references of all decoder layers, has shape
              (num_decoder_layers, bs, num_queries, 5). The coordinates are
              arranged as ``(cx, cy, w, h, angle_norm)``.
        """
        intermediate = []
        intermediate_reference_points = [reference_points]
        for lid, layer in enumerate(self.layers):
            reference_points_input = self._get_reference_points_input(
                reference_points, valid_ratios)
            self_query_pos = self.ref_point_head(
                coordinate_to_encoding(reference_points_input[:, :, 0, :]))
            cross_reference_points_input, reference_angle_input = \
                self._prepare_rotated_attn_inputs(reference_points,
                                                  reference_points_input)
            if self.canonicalize_cross_query_pos:
                cross_query_pos_reference = cross_reference_points_input
            else:
                cross_query_pos_reference = reference_points_input
            cross_query_pos = self.ref_point_head(
                coordinate_to_encoding(cross_query_pos_reference[:, :, 0, :]))
            if reference_angle_input is not None:
                kwargs['reference_angles'] = reference_angle_input

            query = layer(
                query,
                query_pos=self_query_pos,
                self_query_pos=self_query_pos,
                cross_query_pos=cross_query_pos,
                value=value,
                key_padding_mask=key_padding_mask,
                self_attn_mask=self_attn_mask,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                valid_ratios=valid_ratios,
                reference_points=cross_reference_points_input,
                **kwargs)

            if reg_branches is not None:
                tmp = reg_branches[lid](query)
                assert reference_points.shape[-1] == 5
                new_reference_points = tmp + inverse_sigmoid(
                    reference_points, eps=1e-3)
                new_reference_points = new_reference_points.sigmoid()
                reference_points = new_reference_points.detach()

            if self.return_intermediate:
                intermediate.append(self.norm(query))
                intermediate_reference_points.append(new_reference_points)
                # NOTE this is for the "Look Forward Twice" module,
                # in the DeformDETR, reference_points was appended.

        if self.return_intermediate:
            return torch.stack(intermediate), torch.stack(
                intermediate_reference_points)

        return query, reference_points

class RotatedCdnQueryGenerator(CdnQueryGenerator):
    """Implement query generator of the Contrastive denoising (CDN) proposed in
    `DINO: DETR with Improved DeNoising Anchor Boxes for End-to-End Object
    Detection <https://arxiv.org/abs/2203.03605>`_

    Code is modified from the `official github repo
    <https://github.com/IDEA-Research/DINO>`_.

    Args:
        num_classes (int): Number of object classes.
        embed_dims (int): The embedding dimensions of the generated queries.
        num_matching_queries (int): The queries number of the matching part.
            Used for generating dn_mask.
        label_noise_scale (float): The scale of label noise, defaults to 0.5.
        box_noise_scale (float): The scale of box noise, defaults to 1.0.
        group_cfg (:obj:`ConfigDict` or dict, optional): The config of the
            denoising queries grouping, includes `dynamic`, `num_dn_queries`,
            and `num_groups`. Two grouping strategies, 'static dn groups' and
            'dynamic dn groups', are supported. When `dynamic` is `False`,
            the `num_groups` should be set, and the number of denoising query
            groups will always be `num_groups`. When `dynamic` is `True`, the
            `num_dn_queries` should be set, and the group number will be
            dynamic to ensure that the denoising queries number will not exceed
            `num_dn_queries` to prevent large fluctuations of memory. Defaults
            to `None`.
    """

    supported_box_noise_formats = ('xywh', 'xyxy')

    def __init__(self,
                 angle_version: str = 'le90',
                 angle_noise_scale: Optional[float] = None,
                 box_noise_format: str = 'xywh',
                 *args,
                 **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if box_noise_format not in self.supported_box_noise_formats:
            raise ValueError(
                f'Unsupported box_noise_format: {box_noise_format!r}; '
                f'expected one of {self.supported_box_noise_formats}.')
        self.angle_version = angle_version
        self.angle_noise_scale = angle_noise_scale
        self.box_noise_format = box_noise_format

    def __call__(self, batch_data_samples: SampleList) -> tuple:
        """Generate contrastive denoising (cdn) queries with ground truth.

        Descriptions of the Number Values in code and comments:
            - num_target_total: the total target number of the input batch
              samples.
            - max_num_target: the max target number of the input batch samples.
            - num_noisy_targets: the total targets number after adding noise,
              i.e., num_target_total * num_groups * 2.
            - num_denoising_queries: the length of the output batched queries,
              i.e., max_num_target * num_groups * 2.

        NOTE The format of input bboxes in batch_data_samples is unnormalized
        rotated boxes in ``(cx, cy, w, h, angle)`` format, and the output
        bbox queries are embedded by normalized
        ``(cx, cy, w, h, angle_norm)`` boxes going through inverse_sigmoid.

        Args:
            batch_data_samples (list[:obj:`DetDataSample`]): List of the batch
                data samples, each includes `gt_instance` which has attributes
                `bboxes` and `labels`. The `bboxes` has unnormalized coordinate
                format (x, y, x, y).

        Returns:
            tuple: The outputs of the dn query generator.

            - dn_label_query (Tensor): The output content queries for denoising
              part, has shape (bs, num_denoising_queries, dim), where
              `num_denoising_queries = max_num_target * num_groups * 2`.
            - dn_bbox_query (Tensor): The output reference bboxes as positions
              of queries for denoising part, which are embedded by normalized
              ``(cx, cy, w, h, angle_norm)`` boxes going through
              inverse_sigmoid, has shape (bs, num_denoising_queries, 5) with
              the last dimension arranged as
              ``(cx, cy, w, h, angle_norm)``.
            - attn_mask (Tensor): The attention mask to prevent information
              leakage from different denoising groups and matching parts,
              will be used as `self_attn_mask` of the `decoder`, has shape
              (num_queries_total, num_queries_total), where `num_queries_total`
              is the sum of `num_denoising_queries` and `num_matching_queries`.
            - dn_meta (Dict[str, int]): The dictionary saves information about
              group collation, including 'num_denoising_queries' and
              'num_denoising_groups'. It will be used for split outputs of
              denoising and matching parts and loss calculation.
        """
        # normalize bbox and collate ground truth (gt)
        gt_labels_list = []
        gt_bboxes_list = []
        gt_image_sizes_list = []
        for sample in batch_data_samples:
            img_h, img_w = sample.img_shape
            bboxes = sample.gt_instances.bboxes.regularize_boxes(
                self.angle_version)  # xywha unnormalized
            factor = bboxes.new_tensor([img_w, img_h, img_w, img_h,
                                        1]).unsqueeze(0)
            bboxes_normalized = bboxes / factor  # xywh normalized, angle unchanged
            gt_bboxes_list.append(bboxes_normalized)
            gt_labels_list.append(sample.gt_instances.labels)
            gt_image_sizes_list.append(
                bboxes.new_tensor([[img_h, img_w]]).expand(len(bboxes), -1))
        gt_labels = torch.cat(gt_labels_list)  # (num_target_total,)
        gt_bboxes = torch.cat(gt_bboxes_list)
        gt_image_sizes = (
            torch.cat(gt_image_sizes_list)
            if gt_image_sizes_list else gt_bboxes.new_zeros((0, 2)))

        num_target_list = [len(bboxes) for bboxes in gt_bboxes_list]
        max_num_target = max(num_target_list)
        num_groups = self.get_num_groups(max_num_target)

        dn_label_query = self.generate_dn_label_query(gt_labels, num_groups)
        dn_bbox_query = self.generate_dn_bbox_query(
            gt_bboxes, num_groups, image_sizes=gt_image_sizes)

        # The `batch_idx` saves the batch index of the corresponding sample
        # for each target, has shape (num_target_total).
        batch_idx = torch.cat([
            torch.full_like(t.long(), i) for i, t in enumerate(gt_labels_list)
        ])
        dn_label_query, dn_bbox_query = self.collate_dn_queries(
            dn_label_query, dn_bbox_query, batch_idx, len(batch_data_samples),
            num_groups)

        attn_mask = self.generate_dn_mask(
            max_num_target, num_groups, device=dn_label_query.device)

        dn_meta = dict(
            num_denoising_queries=int(max_num_target * 2 * num_groups),
            num_denoising_groups=num_groups)

        return dn_label_query, dn_bbox_query, attn_mask, dn_meta

    def generate_dn_bbox_query(self,
                               gt_bboxes: Tensor,
                               num_groups: int,
                               image_sizes: Optional[Tensor] = None) -> Tensor:
        """Generate noisy bboxes and their query embeddings.

        The strategy for generating noisy bboxes is as follow:

        .. code:: text

            +--------------------+
            |      negative      |
            |    +----------+    |
            |    | positive |    |
            |    |    +-----|----+------------+
            |    |    |     |    |            |
            |    +----+-----+    |            |
            |         |          |            |
            +---------+----------+            |
                      |                       |
                      |        gt bbox        |
                      |                       |
                      |             +---------+----------+
                      |             |         |          |
                      |             |    +----+-----+    |
                      |             |    |    |     |    |
                      +-------------|--- +----+     |    |
                                    |    | positive |    |
                                    |    +----------+    |
                                    |      negative      |
                                    +--------------------+

         Formats:
         - ``xyxy``: DINO corner shell on image-axis normalized AABB params.
         - ``xywh``: independent center/size noise on normalized params.

        Args:
            gt_bboxes (Tensor): The concatenated gt bboxes of all samples
                in the batch, has shape (num_target_total, 5) with the last
                dimension arranged as ``(cx, cy, w, h, angle)`` where
                `num_target_total = sum(num_target_list)`.
            num_groups (int): The number of denoising query groups.
            image_sizes (Tensor, optional): Per-target ``(H, W)`` with shape
                ``(num_target_total, 2)``. Reserved for derived noise formats.

        Returns:
            Tensor: The output noisy bboxes, which are embedded by normalized
            ``(cx, cy, w, h, angle_norm)`` boxes going through
            inverse_sigmoid, has shape (num_noisy_targets, 5) with the last
            dimension arranged as ``(cx, cy, w, h, angle_norm)``, where
            `num_noisy_targets = num_target_total * num_groups * 2`.
        """
        assert self.box_noise_scale > 0
        device = gt_bboxes.device
        num_target = len(gt_bboxes)
        if image_sizes is not None and tuple(image_sizes.shape) != (num_target,
                                                                    2):
            raise ValueError(
                'image_sizes must have shape (num_target_total, 2) as (H, W), '
                f'got {tuple(image_sizes.shape)}.')

        # expand gt_bboxes as groups
        gt_bboxes_expand = gt_bboxes[..., :4].repeat(
            2 * num_groups, 1)  # xywh normalized
        gt_angles_expand = gt_bboxes[..., 4].repeat(2 * num_groups, 1).view(
            -1)  # angle unnormalized

        # obtain index of negative queries in gt_bboxes_expand
        positive_idx = torch.arange(
            num_target, dtype=torch.long, device=device)
        positive_idx = positive_idx.unsqueeze(0).repeat(num_groups, 1)
        positive_idx += 2 * num_target * torch.arange(
            num_groups, dtype=torch.long, device=device)[:, None]
        positive_idx = positive_idx.flatten()
        negative_idx = positive_idx + num_target

        # determine the sign of each element in the random part of the added
        # noise to be positive or negative randomly.
        rand_sign = torch.randint_like(
            gt_bboxes_expand, low=0, high=2,
            dtype=torch.float32) * 2.0 - 1.0  # [low, high), 1 or -1, randomly

        # calculate the random part of the added noise
        rand_part = torch.rand_like(gt_bboxes_expand)  # [0, 1)
        rand_part[negative_idx] += 1.0  # pos: [0, 1); neg: [1, 2)
        rand_part *= rand_sign  # pos: (-1, 1); neg: (-2, -1] U [1, 2)

        noisy_bboxes_expand = self._apply_spatial_box_noise(
            gt_bboxes_expand,
            gt_angles_expand,
            rand_part,
            num_groups=num_groups,
            image_sizes=image_sizes)
        noisy_bboxes_expand = noisy_bboxes_expand.clamp(min=0.0, max=1.0)

        # add noise to the angles
        if self.angle_noise_scale:
            rand_sign = torch.randint_like(
                # [low, high), 1 or -1, randomly
                gt_angles_expand, low=0, high=2, dtype=torch.float32) * 2.0 - 1.0
            rand_part = torch.rand_like(gt_angles_expand)  # [0, 1)
            rand_part[negative_idx] += 1.0  # pos: [0, 1); neg: [1, 2)
            rand_part *= rand_sign  # pos: (-1, 1); neg: (-2, -1] U [1, 2)
            noisy_angles_expand = norm_angle(
                gt_angles_expand + rand_part * self.angle_noise_scale, self.angle_version)

            noisy_angles_expand = normalize_rotated_angle(
                noisy_angles_expand, self.angle_version)

        else:
            noisy_angles_expand = gt_angles_expand
            noisy_angles_expand = normalize_rotated_angle(
                noisy_angles_expand, self.angle_version)

        dn_bbox_query = torch.cat(
            [noisy_bboxes_expand,
             noisy_angles_expand.unsqueeze(-1)], dim=-1)
        dn_bbox_query = inverse_sigmoid(dn_bbox_query, eps=1e-3)
        return dn_bbox_query

    def _apply_spatial_box_noise(self,
                                 gt_bboxes_expand: Tensor,
                                 gt_angles_expand: Tensor,
                                 rand_part: Tensor,
                                 num_groups: int,
                                 image_sizes: Optional[Tensor] = None
                                 ) -> Tensor:
        """Apply spatial CDN noise to expanded xywh boxes.

        Default path only supports official ``xywh`` / ``xyxy``. Derived
        generators may override this hook for project-specific formats.
        """
        del num_groups, image_sizes  # reserved for derived formats
        bboxes_whwh = gt_bboxes_expand[:, 2:].repeat(1, 2)
        box_noise = torch.mul(
            rand_part, bboxes_whwh) * self.box_noise_scale / 2
        if self.box_noise_format == 'xyxy':
            return bbox_xyxy_to_cxcywh(
                bbox_cxcywh_to_xyxy(gt_bboxes_expand) + box_noise)
        if self.box_noise_format == 'xywh':
            return gt_bboxes_expand + box_noise
        raise ValueError(
            f'Unsupported box_noise_format: {self.box_noise_format!r}; '
            f'expected one of {self.supported_box_noise_formats}.')

    def collate_dn_queries(self, input_label_query: Tensor,
                           input_bbox_query: Tensor, batch_idx: Tensor,
                           batch_size: int, num_groups: int) -> Tuple[Tensor]:
        """Collate generated queries to obtain batched dn queries.

        The strategy for query collation is as follow:

        .. code:: text

                    input_queries (num_target_total, query_dim)
            P_A1 P_B1 P_B2 N_A1 N_B1 N_B2 P'A1 P'B1 P'B2 N'A1 N'B1 N'B2
              |________ group1 ________|    |________ group2 ________|
                                         |
                                         V
                      P_A1 Pad0 N_A1 Pad0 P'A1 Pad0 N'A1 Pad0
                      P_B1 P_B2 N_B1 N_B2 P'B1 P'B2 N'B1 N'B2
                       |____ group1 ____| |____ group2 ____|
             batched_queries (batch_size, max_num_target, query_dim)

            where query_dim is 5 for bbox and self.embed_dims for label.
            Notation: _-group 1; '-group 2;
                      A-Sample1(has 1 target); B-sample2(has 2 targets)

        Args:
            input_label_query (Tensor): The generated label queries of all
                targets, has shape (num_target_total, embed_dims) where
                `num_target_total = sum(num_target_list)`.
            input_bbox_query (Tensor): The generated bbox queries of all
                targets, has shape (num_target_total, 5) with the last
                dimension arranged as ``(cx, cy, w, h, angle_norm)``.
            batch_idx (Tensor): The batch index of the corresponding sample
                for each target, has shape (num_target_total).
            batch_size (int): The size of the input batch.
            num_groups (int): The number of denoising query groups.

        Returns:
            tuple[Tensor]: Output batched label and bbox queries.
            - batched_label_query (Tensor): The output batched label queries,
              has shape (batch_size, max_num_target, embed_dims).
            - batched_bbox_query (Tensor): The output batched bbox queries,
              has shape (batch_size, max_num_target, 5) with the last
              dimension arranged as ``(cx, cy, w, h, angle_norm)``.
        """
        device = input_label_query.device
        num_target_list = [
            torch.sum(batch_idx == idx) for idx in range(batch_size)
        ]
        max_num_target = max(num_target_list)
        num_denoising_queries = int(max_num_target * 2 * num_groups)

        map_query_index = torch.cat([
            torch.arange(num_target, device=device)
            for num_target in num_target_list
        ])
        map_query_index = torch.cat([
            map_query_index + max_num_target * i for i in range(2 * num_groups)
        ]).long()
        batch_idx_expand = batch_idx.repeat(2 * num_groups, 1).view(-1)
        mapper = (batch_idx_expand, map_query_index)

        batched_label_query = torch.zeros(
            batch_size, num_denoising_queries, self.embed_dims, device=device)
        batched_bbox_query = torch.zeros(
            batch_size, num_denoising_queries, 5, device=device)

        batched_label_query[mapper] = input_label_query
        batched_bbox_query[mapper] = input_bbox_query
        return batched_label_query, batched_bbox_query

@MODELS.register_module(force=True)
class RotatedRTDETRTransformerDecoder(RotatedDinoTransformerDecoder):
    """Transformer decoder of RT-DETR."""

    def _init_layers(self) -> None:
        """Initialize decoder layers."""
        super()._init_layers()
        self.norm = nn.Identity()

    def forward(
        self,
        query: Tensor,
        value: Tensor,
        key_padding_mask: Tensor,
        self_attn_mask: Tensor,
        reference_points: Tensor,
        spatial_shapes: Tensor,
        level_start_index: Tensor,
        valid_ratios: Tensor,
        reg_branches: nn.ModuleList,
        cls_branches: nn.ModuleList,
        **kwargs,
    ) -> Tuple[List[Tensor], Tuple[List[Tensor], List[Tensor]]]:
        """Forward function of Transformer decoder.

        Args:
            query (Tensor): The input query, has shape (num_queries, bs, dim).
            value (Tensor): The input values, has shape (num_value, bs, dim).
            key_padding_mask (Tensor): The `key_padding_mask` of `self_attn`
                input. ByteTensor, has shape (num_queries, bs).
            self_attn_mask (Tensor): The attention mask to prevent information
                leakage from different denoising groups and matching parts, has
                shape (num_queries_total, num_queries_total). It is `None` when
                `self.training` is `False`.
            reference_points (Tensor): The initial unactivated reference, has
                shape (bs, num_queries, 5) with the last dimension arranged
                as ``(cx, cy, w, h, angle_norm)``.
            spatial_shapes (Tensor): Spatial shapes of features in all levels,
                has shape (num_levels, 2), last dimension represents (h, w).
            level_start_index (Tensor): The start index of each level.
                A tensor has shape (num_levels, ) and can be represented
                as [0, h_0*w_0, h_0*w_0+h_1*w_1, ...].
            valid_ratios (Tensor): The ratios of the valid width and the valid
                height relative to the width and the height of features in all
                levels, has shape (bs, num_levels, 2).
            reg_branches: (obj:`nn.ModuleList`): Used for refining the
                regression results.
            cls_branches: (obj:`nn.ModuleList`): Used for classification
                results.

        Returns:
            tuple[Tensor]: Output queries and references of Transformer
                decoder

            - query (Tensor): Output embeddings of the last decoder, has
              shape (num_queries, bs, embed_dims) when `return_intermediate`
              is `False`. Otherwise, Intermediate output embeddings of all
              decoder layers, has shape (num_decoder_layers, num_queries, bs,
              embed_dims).
            - reference_points (Tensor): The reference of the last decoder
              layer, has shape (bs, num_queries, 5) when
              `return_intermediate` is `False`. Otherwise, Intermediate
              references of all decoder layers are converted to per-layer
              classification scores and normalized rotated boxes.
        """
        assert self.return_intermediate
        assert reg_branches is not None
        assert cls_branches is not None
        assert reference_points.shape[-1] == 5

        eval_idx = kwargs.pop('eval_idx', -1)
        if eval_idx < 0:
            eval_idx += self.num_layers
            assert eval_idx >= 0

        hidden_states = []
        all_layers_outputs_classes = []
        all_layers_outputs_coords = []
        for lid, layer in enumerate(self.layers):
            reference_points_input = self._get_reference_points_input(
                reference_points, valid_ratios)
            self_query_pos = self.ref_point_head(
                coordinate_to_encoding(reference_points_input[:, :, 0, :]))
            cross_reference_points_input, reference_angle_input = \
                self._prepare_rotated_attn_inputs(reference_points, reference_points_input)
            cross_query_pos = self.ref_point_head(
                coordinate_to_encoding(
                    cross_reference_points_input[:, :, 0, :]))

            layer_kwargs = dict(kwargs)
            if reference_angle_input is not None:
                layer_kwargs['reference_angles'] = reference_angle_input

            query = layer(
                query,
                query_pos=self_query_pos,
                self_query_pos=self_query_pos,
                cross_query_pos=cross_query_pos,
                value=value,
                key_padding_mask=key_padding_mask,
                self_attn_mask=self_attn_mask,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                valid_ratios=valid_ratios,
                reference_points=cross_reference_points_input,
                **layer_kwargs)

            tmp = reg_branches[lid](query)

            if self.training or lid == eval_idx:
                hidden_states.append(query)
                all_layers_outputs_classes.append(cls_branches[lid](query))
                all_layers_outputs_coords.append(
                    (tmp + inverse_sigmoid(reference_points, eps=1e-3)).sigmoid())

                if not self.training or lid == self.num_layers - 1:
                    break

            unact_reference_points = tmp + \
                inverse_sigmoid(reference_points, eps=1e-3).detach()
            reference_points = unact_reference_points.sigmoid().detach()

        return hidden_states, (all_layers_outputs_classes,
                               all_layers_outputs_coords)
