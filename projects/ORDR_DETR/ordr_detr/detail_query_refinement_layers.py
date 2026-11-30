import copy
from typing import List, Optional, Sequence, Tuple

import torch
from mmdet.models.layers.transformer import inverse_sigmoid
from mmdet.models.layers.transformer.utils import coordinate_to_encoding
from mmdet.structures.bbox import bbox2roi
from torch import Tensor, nn

from mmrotate.registry import MODELS

from projects.RotatedRTDETR.rotated_rtdetr.rotated_rtdetr_layers import (
    RotatedRTDETRTransformerDecoder)


class DetailQueryRefinementLayer(nn.Module):

    def __init__(self,
                 detail_dims: int,
                 embed_dims: int,
                 num_strip_bins: int = 5,
                 gate_bias: float = -2.0,
                 dropout: float = 0.0) -> None:
        super().__init__()
        self.num_strip_bins = int(num_strip_bins)
        self.height_pool = nn.AdaptiveAvgPool2d((self.num_strip_bins, 1))
        self.width_pool = nn.AdaptiveAvgPool2d((1, self.num_strip_bins))
        self.height_proj = nn.Linear(detail_dims * self.num_strip_bins,
                                     embed_dims)
        self.width_proj = nn.Linear(detail_dims * self.num_strip_bins,
                                    embed_dims)
        self.detail_proj = nn.Linear(embed_dims * 2, embed_dims)
        self.gate_fc = nn.Linear(embed_dims * 2, embed_dims)
        self.gate_proj = nn.Linear(embed_dims, embed_dims)
        self.activation = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embed_dims)
        nn.init.constant_(self.gate_proj.bias, gate_bias)

    def forward(self, query: Tensor, roi_features: Tensor) -> Tensor:
        batch_size, num_queries, _ = query.shape
        height_token = self.height_pool(roi_features).flatten(1)
        height_token = self.height_proj(height_token).view(
            batch_size, num_queries, -1)
        width_token = self.width_pool(roi_features).flatten(1)
        width_token = self.width_proj(width_token).view(
            batch_size, num_queries, -1)
        detail_token = self.detail_proj(
            torch.cat([height_token, width_token], dim=-1))

        gate_input = torch.cat([query, detail_token], dim=-1)
        gate = torch.sigmoid(
            self.gate_proj(self.activation(self.gate_fc(gate_input))))
        return self.norm(query + self.dropout(gate * detail_token))


@MODELS.register_module(force=True)
class DQRRTDETRTransformerDecoder(RotatedRTDETRTransformerDecoder):

    def __init__(self,
                 *args,
                 dqr_cfg: Optional[dict] = None,
                 **kwargs) -> None:
        self.dqr_cfg = copy.deepcopy(dqr_cfg) or {}
        self.dqr_layers_cfg = tuple(self.dqr_cfg.pop('dqr_layers', ()))
        self.bbox_roi_extractor = self.dqr_cfg.pop('bbox_roi_extractor', None)
        super().__init__(*args, **kwargs)

    def _init_layers(self) -> None:
        super()._init_layers()
        self._init_dqr_modules()

    def _init_dqr_modules(self) -> None:
        self.dqr_layers = self._normalize_dqr_layers(self.dqr_layers_cfg)
        self.bbox_roi_extractors = nn.ModuleDict()
        self.dqr_modules = nn.ModuleDict()

        if self.bbox_roi_extractor is None:
            return

        for layer_id in self.dqr_layers:
            bbox_roi_extractor = MODELS.build(
                copy.deepcopy(self.bbox_roi_extractor))
            dqr_cfg = copy.deepcopy(self.dqr_cfg)
            dqr_cfg.setdefault('detail_dims', bbox_roi_extractor.out_channels)
            dqr_cfg.setdefault('embed_dims', self.embed_dims)
            self.bbox_roi_extractors[str(layer_id)] = bbox_roi_extractor
            self.dqr_modules[str(layer_id)] = DetailQueryRefinementLayer(
                **dqr_cfg)

    def _normalize_dqr_layers(self,
                              dqr_layers: Sequence[int]) -> Tuple[int, ...]:
        normalized_layers = []
        for layer_id in dqr_layers:
            layer_id = int(layer_id)
            if layer_id < 0:
                layer_id += self.num_layers
            if layer_id < 0 or layer_id >= self.num_layers:
                raise ValueError(f'Invalid DQR layer index: {layer_id}.')
            normalized_layers.append(layer_id)
        return tuple(sorted(set(normalized_layers)))

    def _build_detail_rois(self, reference_points: Tensor,
                           image_whwh: Tensor) -> Tensor:
        reference_points = reference_points.detach()
        reference_bboxes_xywh = reference_points[..., :4] * image_whwh
        reference_angles = self._denormalize_angles(
            reference_points[..., -1]).unsqueeze(-1)
        reference_bboxes = torch.cat(
            [reference_bboxes_xywh, reference_angles], dim=-1)
        return bbox2roi([bboxes for bboxes in reference_bboxes])

    def _apply_detail_query_refinement(
            self,
            layer_id: int,
            query: Tensor,
            reference_points: Tensor,
            detail_features: Optional[Tuple[Tensor, ...]],
            image_whwh: Optional[Tensor]) -> Tensor:
        if detail_features is None or image_whwh is None:
            return query
        if str(layer_id) not in self.dqr_modules:
            return query

        bbox_roi_extractor = self.bbox_roi_extractors[str(layer_id)]
        rois = self._build_detail_rois(reference_points, image_whwh)
        roi_features = bbox_roi_extractor(
            detail_features[:bbox_roi_extractor.num_inputs], rois)
        return self.dqr_modules[str(layer_id)](query, roi_features)

    def _forward_layer(
            self,
            layer: nn.Module,
            layer_id: int,
            query: Tensor,
            self_query_pos: Tensor,
            cross_query_pos: Tensor,
            value: Tensor,
            key_padding_mask: Tensor,
            self_attn_mask: Tensor,
            dqr_reference_points: Tensor,
            spatial_shapes: Tensor,
            level_start_index: Tensor,
            valid_ratios: Tensor,
            detail_features: Optional[Tuple[Tensor, ...]],
            image_whwh: Optional[Tensor],
            **kwargs) -> Tensor:
        query = layer.self_attn(
            query=query,
            key=query,
            value=query,
            query_pos=self_query_pos,
            key_pos=self_query_pos,
            attn_mask=self_attn_mask)
        query = layer.norms[0](query)
        query = self._apply_detail_query_refinement(
            layer_id, query, dqr_reference_points, detail_features,
            image_whwh)
        query = layer.cross_attn(
            query=query,
            value=value,
            query_pos=cross_query_pos,
            key_padding_mask=key_padding_mask,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            **kwargs)
        query = layer.norms[1](query)
        query = layer.ffn(query)
        query = layer.norms[2](query)
        return query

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
        rank_branches: nn.ModuleList,
        cls_branches: nn.ModuleList,
        detail_features: Optional[Tuple[Tensor, ...]] = None,
        image_whwh: Optional[Tensor] = None,
        **kwargs,
    ) -> Tuple[List[Tensor], Tuple[List[Tensor], List[Tensor], List[Tensor]]]:
        assert self.return_intermediate
        assert reg_branches is not None
        assert rank_branches is not None
        assert cls_branches is not None
        assert reference_points.shape[-1] == 5

        eval_idx = kwargs.pop('eval_idx', -1)
        if eval_idx < 0:
            eval_idx += self.num_layers
            assert eval_idx >= 0

        hidden_states = []
        all_layers_outputs_ranks = []
        all_layers_outputs_classes = []
        all_layers_outputs_coords = []
        for layer_id, layer in enumerate(self.layers):
            reference_points_input = self._get_reference_points_input(
                reference_points, valid_ratios)
            self_query_pos = self.ref_point_head(
                coordinate_to_encoding(reference_points_input[:, :, 0, :]))
            cross_reference_points_input, reference_angle_input = \
                self._prepare_rotated_attn_inputs(reference_points,
                                                  reference_points_input)
            cross_query_pos = self.ref_point_head(
                coordinate_to_encoding(
                    cross_reference_points_input[:, :, 0, :]))

            layer_kwargs = dict(kwargs)
            if reference_angle_input is not None:
                layer_kwargs['reference_angles'] = reference_angle_input

            query = self._forward_layer(
                layer=layer,
                layer_id=layer_id,
                query=query,
                self_query_pos=self_query_pos,
                cross_query_pos=cross_query_pos,
                value=value,
                key_padding_mask=key_padding_mask,
                self_attn_mask=self_attn_mask,
                dqr_reference_points=reference_points,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                valid_ratios=valid_ratios,
                detail_features=detail_features,
                image_whwh=image_whwh,
                reference_points=cross_reference_points_input,
                **layer_kwargs)

            hidden = self.norm(query)
            tmp = reg_branches[layer_id](hidden)

            if self.training or layer_id == eval_idx:
                hidden_states.append(hidden)
                all_layers_outputs_ranks.append(
                    rank_branches[layer_id](hidden))
                all_layers_outputs_classes.append(
                    cls_branches[layer_id](hidden))
                all_layers_outputs_coords.append(
                    (tmp + inverse_sigmoid(reference_points, eps=1e-3)).sigmoid())

                if not self.training or layer_id == self.num_layers - 1:
                    break

            unact_reference_points = tmp + \
                inverse_sigmoid(reference_points, eps=1e-3).detach()
            reference_points = unact_reference_points.sigmoid().detach()

        return hidden_states, (all_layers_outputs_ranks,
                               all_layers_outputs_classes,
                               all_layers_outputs_coords)
