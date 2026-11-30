import copy
from typing import Dict, Optional, Tuple

import torch
from mmcv.cnn import ConvModule
from mmdet.structures import OptSampleList
from torch import Tensor, nn

from mmrotate.registry import MODELS

from projects.RotatedRTDETR.rotated_rtdetr.rtdetr_encoder import (
    RTDETRHybridEncoder)
from projects.RotatedRTDETR.rotated_rtdetr.rotated_rtdetr import (
    RotatedRTDETR)
from .detail_query_refinement_layers import DQRRTDETRTransformerDecoder


@MODELS.register_module(force=True)
class ORDRRTDETR(RotatedRTDETR):

    def __init__(self,
                 *args,
                 detail_encoder: Optional[dict] = None,
                 **kwargs) -> None:
        self.detail_encoder_cfg = copy.deepcopy(detail_encoder) or dict(
            in_channels=256,
            out_channels=128,
            kernel_size=1,
            norm_cfg=dict(type='GN', num_groups=32),
            act_cfg=None)
        super().__init__(*args, **kwargs)

    def _init_layers(self) -> None:
        self.encoder = RTDETRHybridEncoder(**self.encoder)
        decoder_cfg = copy.deepcopy(self.decoder)
        self.decoder = DQRRTDETRTransformerDecoder(**decoder_cfg)
        self.embed_dims = self.decoder.embed_dims
        self.memory_trans_fc = nn.Linear(self.embed_dims, self.embed_dims)
        self.memory_trans_norm = nn.LayerNorm(self.embed_dims)
        self.with_detail_query_refinement = bool(
            getattr(self.decoder, 'dqr_layers', ())
            and getattr(self.decoder, 'bbox_roi_extractor', None) is not None)
        if self.with_detail_query_refinement:
            self.detail_encoder = ConvModule(
                **copy.deepcopy(self.detail_encoder_cfg))
        else:
            self.detail_encoder = None

    def init_weights(self) -> None:
        super().init_weights()
        if self.detail_encoder is None:
            return
        for p in self.detail_encoder.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    @staticmethod
    def _build_image_whwh(reference_tensor: Tensor,
                          batch_data_samples: OptSampleList) -> Tensor:
        image_whwh = []
        for batch_data_sample in batch_data_samples:
            img_shape = getattr(batch_data_sample, 'img_shape', None)
            if img_shape is None:
                img_shape = batch_data_sample.metainfo['img_shape']
            img_h, img_w = img_shape[:2]
            image_whwh.append(
                reference_tensor.new_tensor([img_w, img_h, img_w, img_h]))
        return torch.stack(image_whwh, dim=0)[:, None, :]

    def extract_feat(self, batch_inputs: Tensor) -> Dict[str, Tuple[Tensor, ...]]:
        backbone_feats = self.backbone(batch_inputs)
        assert len(backbone_feats) == 4, \
            'ORDRRTDETR expects C2-C5 features from the backbone.'
        main_features = self.neck(backbone_feats[1:])
        if not self.with_detail_query_refinement:
            return main_features
        detail_feature = self.detail_encoder(backbone_feats[0])
        return dict(
            main_features=main_features,
            detail_features=(detail_feature, ))

    def pre_decoder(
        self,
        memory: Tensor,
        memory_mask: Tensor,
        spatial_shapes: Tensor,
        batch_data_samples: OptSampleList = None,
    ) -> Tuple[Dict]:
        bs, _, embed_dims = memory.shape

        output_memory, output_proposals = self.gen_encoder_output_proposals(
            memory, memory_mask, spatial_shapes)
        enc_outputs_rank = self.bbox_head.rank_branches[
            self.decoder.num_layers](output_memory)

        topk_indices = torch.topk(
            enc_outputs_rank[..., 0], k=self.num_queries, dim=1)[1]
        query = torch.gather(output_memory, 1,
                             topk_indices.unsqueeze(-1).repeat(
                                 1, 1, embed_dims))
        topk_output_proposals = torch.gather(
            output_proposals, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, 5))
        topk_coords_unact = self.bbox_head.reg_branches[
            self.decoder.num_layers](query) + topk_output_proposals

        if self.training:
            topk_rank_score = torch.gather(
                enc_outputs_rank, 1,
                topk_indices.unsqueeze(-1).repeat(1, 1, 1))
            topk_coords = topk_coords_unact.sigmoid()
            topk_coords_unact = topk_coords_unact.detach()

            dn_label_query, dn_bbox_query, dn_mask, dn_meta = \
                self.dn_query_generator(batch_data_samples)
            query = query.detach()
            query = torch.cat([dn_label_query, query], dim=1)
            dn_bbox_query = dn_bbox_query.type_as(topk_coords_unact)
            reference_points = torch.cat([dn_bbox_query, topk_coords_unact],
                                         dim=1)
        else:
            reference_points = topk_coords_unact
            dn_mask, dn_meta = None, None
        reference_points = reference_points.sigmoid()

        decoder_inputs_dict = dict(
            query=query,
            memory=memory,
            reference_points=reference_points,
            dn_mask=dn_mask,
            rank_branches=self.bbox_head.rank_branches,
            cls_branches=self.bbox_head.cls_branches,
            eval_idx=self.eval_idx)

        if self.with_detail_query_refinement and batch_data_samples is not None:
            decoder_inputs_dict['image_whwh'] = self._build_image_whwh(
                memory, batch_data_samples)

        head_inputs_dict = dict(
            enc_outputs_rank=topk_rank_score,
            enc_outputs_coord=topk_coords,
            dn_meta=dn_meta) if self.training else dict()
        return decoder_inputs_dict, head_inputs_dict

    def forward_transformer(
        self,
        img_feats,
        batch_data_samples: OptSampleList = None,
    ) -> Dict:
        if isinstance(img_feats, dict):
            main_features = img_feats['main_features']
            detail_features = img_feats.get('detail_features')
        else:
            main_features = img_feats
            detail_features = None

        encoder_inputs_dict, decoder_inputs_dict = self.pre_transformer(
            main_features, batch_data_samples)
        encoder_outputs_dict = self.forward_encoder(**encoder_inputs_dict)

        tmp_dec_in, head_inputs_dict = self.pre_decoder(
            **encoder_outputs_dict, batch_data_samples=batch_data_samples)
        decoder_inputs_dict.update(tmp_dec_in)
        if detail_features is not None:
            decoder_inputs_dict['detail_features'] = detail_features

        decoder_outputs_dict = self.forward_decoder(**decoder_inputs_dict)
        head_inputs_dict.update(decoder_outputs_dict)
        return head_inputs_dict
