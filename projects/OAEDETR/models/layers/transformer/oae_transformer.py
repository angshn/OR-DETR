from mmdet.models.layers import DinoTransformerDecoder, MLP, DeformableDetrTransformerDecoderLayer
from torch import Tensor, nn
from mmengine.model import ModuleList

import torch
from typing import Tuple

import torch
from torch import Tensor, nn

from mmdet.structures.bbox import bbox_cxcywh_to_xyxy
from mmdet.models.layers.transformer.utils import MLP, coordinate_to_encoding, inverse_sigmoid
from mmdet.registry import TASK_UTILS


class OAETransformerDecoder(DinoTransformerDecoder):
    def __init__(self,
                 *args,
                 num_occlusion_query:int = 500,
                 with_occlusion_relation = False,
                **kwargs) -> None:
        self.num_occlusion_query = num_occlusion_query
        self.with_occlusion_relation = with_occlusion_relation
        super().__init__(*args, **kwargs)
    
    def _init_layers(self) -> None:
        """Initialize decoder layers."""
        # basic layers
        self.layers = ModuleList([
            DeformableDetrTransformerDecoderLayer(**self.layer_cfg)
            for _ in range(self.num_layers)
        ])
        self.embed_dims = self.layers[0].embed_dims

        self.ref_point_head = MLP(self.embed_dims * 2, self.embed_dims,
                                  self.embed_dims, 2)
        self.norm = nn.LayerNorm(self.embed_dims)
        self.iou_calculator = TASK_UTILS.build(dict(type = 'BboxOverlaps2D'))

    def forward(self,
                query: Tensor, 
                value: Tensor, 
                key_padding_mask: Tensor,
                self_attn_mask: Tensor,
                reference_points: Tensor,
                spatial_shapes: Tensor, 
                level_start_index: Tensor,
                valid_ratios: Tensor, 
                reg_branches: nn.ModuleList,
                **kwargs) -> Tuple[Tensor]:

        intermediate = []
        intermediate_reference_points = [reference_points]
        occlusion_relation = self_attn_mask
        # position_relation = self_attn_mask
        for lid, layer in enumerate(self.layers):
            # 先把引用点放缩到原图上
            if reference_points.shape[-1] == 4:
                reference_points_input = \
                    reference_points[:, :, None] * torch.cat(
                        [valid_ratios, valid_ratios], -1)[:, None]
            else:
                assert reference_points.shape[-1] == 2
                reference_points_input = \
                    reference_points[:, :, None] * valid_ratios[:, None]

            query_sine_embed = coordinate_to_encoding(
                reference_points_input[:, :, 0, :])
            
            # 都要过一个MLP，deformable中是一个Linear, [bs, nq, 256]
            query_pos = self.ref_point_head(query_sine_embed)

            query = layer(
                query,
                query_pos=query_pos,
                value=value,
                key_padding_mask=key_padding_mask,
                self_attn_mask=occlusion_relation,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                valid_ratios=valid_ratios,
                reference_points=reference_points_input,
                **kwargs)

            # 更新一次引用点，因为这个reference_points相当于是候选的框，在这个基础上去不断的refine
            if reg_branches is not None:
                tmp = reg_branches[lid](query)
                assert reference_points.shape[-1] == 4
                new_reference_points = tmp + inverse_sigmoid(
                    reference_points, eps=1e-3)
                new_reference_points = new_reference_points.sigmoid()
                reference_points = new_reference_points.detach()

            if self.return_intermediate:
                intermediate.append(self.norm(query))
                intermediate_reference_points.append(new_reference_points)
            if self.with_occlusion_relation:
                tgt_boxes = new_reference_points
                xyxy_tgt_boxes = bbox_cxcywh_to_xyxy(tgt_boxes)
                occlusion_relation: torch.Tensor = self.iou_calculator(xyxy_tgt_boxes, xyxy_tgt_boxes, mode = 'iou').unsqueeze(1).repeat(1,8,1,1).flatten(0,1)
                unself_mask = torch.eye(occlusion_relation.shape[1], device=tgt_boxes.device).unsqueeze(0).repeat(occlusion_relation.shape[0],1,1).contiguous()
                occlusion_relation -= unself_mask

                if self_attn_mask is not None:
                    occlusion_relation.masked_fill_(self_attn_mask, float("-inf"))
        if self.return_intermediate:
            return torch.stack(intermediate), torch.stack(
                intermediate_reference_points)
        return query, reference_points


class OAETransformerDecoderLayer(DeformableDetrTransformerDecoderLayer):
    def forward(self,
                query: Tensor,
                key: Tensor = None,
                value: Tensor = None,
                query_pos: Tensor = None,
                key_pos: Tensor = None,
                self_attn_mask: Tensor = None, 
                cross_attn_mask: Tensor = None,
                key_padding_mask: Tensor = None,
                **kwargs) -> Tensor:

        query = self.self_attn(
            query=query,
            key=query,
            value=query,
            query_pos=query_pos,
            key_pos=query_pos,
            attn_mask=self_attn_mask,
            **kwargs)
        query = self.norms[0](query)
        query = self.cross_attn(
            query=query,
            key=key,
            value=value,
            query_pos=query_pos,
            key_pos=key_pos,
            attn_mask=cross_attn_mask,
            key_padding_mask=key_padding_mask,
            **kwargs)
        query = self.norms[1](query)
        query = self.ffn(query)
        query = self.norms[2](query)

        return query