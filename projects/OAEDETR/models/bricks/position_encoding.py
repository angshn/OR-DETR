import math
import functools
from typing import Tuple, Union

import torch
from torch import Tensor, nn
from .misc import Conv2dNormActivation
from mmdet.registry import TASK_UTILS
from mmdet.structures.bbox import bbox_xyxy_to_cxcywh, bbox_cxcywh_to_xyxy

@functools.lru_cache  # use lru_cache to avoid redundant calculation for dim_t
def get_dim_t(num_pos_feats: int, temperature: int, device: torch.device):
    dim_t = torch.arange(num_pos_feats // 2, dtype=torch.float32, device=device)
    dim_t = temperature**(dim_t * 2 / num_pos_feats)
    return dim_t  # (0, 2, 4, ..., ⌊n/2⌋*2)

def exchange_xy_fn(pos_res):
    index = torch.cat([
        torch.arange(1, -1, -1, device=pos_res.device),
        torch.arange(2, pos_res.shape[-2], device=pos_res.device),
    ])
    pos_res = torch.index_select(pos_res, -2, index)
    return pos_res

def get_sine_pos_embed(
    pos_tensor: Tensor,
    num_pos_feats: int = 128,
    temperature: int = 10000,
    scale: float = 2 * math.pi,
    exchange_xy: bool = True,
) -> Tensor:
    """Generate sine position embedding for a position tensor

    :param pos_tensor: shape as (..., 2*n).
    :param num_pos_feats: projected shape for each float in the tensor, defaults to 128
    :param temperature: the temperature used for scaling the position embedding, defaults to 10000
    :param exchange_xy: exchange pos x and pos. For example,
        input tensor is [x, y], the results will be [pos(y), pos(x)], defaults to True
    :return: position embedding with shape (None, n * num_pos_feats)
    """
    dim_t = get_dim_t(num_pos_feats, temperature, pos_tensor.device) # 计算sE/T_{2k/d_rc}

    pos_res = pos_tensor.unsqueeze(-1) * scale / dim_t
    pos_res = torch.stack((pos_res.sin(), pos_res.cos()), dim=-1).flatten(-2)
    if exchange_xy:
        pos_res = exchange_xy_fn(pos_res)
    pos_res = pos_res.flatten(-2)
    return pos_res


class PositionRelationEmbedding(nn.Module):
    def __init__(
        self,
        embed_dim=256,
        num_heads=8,
        temperature=10000.,
        scale=100.,
        activation_layer=nn.ReLU,
        inplace=True,
    ):
        super().__init__()
        self.pos_proj = Conv2dNormActivation(
            embed_dim * 4,
            num_heads,
            kernel_size=1,
            inplace=inplace,
            norm_layer=None,
            activation_layer=activation_layer,
        )
        self.pos_func = functools.partial(
            get_sine_pos_embed,
            num_pos_feats=embed_dim,
            temperature=temperature,
            scale=scale,
            exchange_xy=False,
        )

    def forward(self, src_boxes: Tensor, tgt_boxes: Tensor = None):
        if tgt_boxes is None:
            tgt_boxes = src_boxes
        # src_boxes: [batch_size, num_boxes1, 4]
        # tgt_boxes: [batch_size, num_boxes2, 4]
        torch._assert(src_boxes.shape[-1] == 4, f"src_boxes much have 4 coordinates")
        torch._assert(tgt_boxes.shape[-1] == 4, f"tgt_boxes must have 4 coordinates")
        with torch.no_grad():
            pos_embed = box_rel_encoding(src_boxes, tgt_boxes)
            pos_embed = self.pos_func(pos_embed).permute(0, 3, 1, 2)
        pos_embed = self.pos_proj(pos_embed)

        return pos_embed.clone()
def box_rel_encoding(src_boxes, tgt_boxes, iou_calculator = None, eps=1e-5, with_iou = False):
    # construct position relation
    xy1, wh1 = src_boxes.split([2, 2], -1)
    xy2, wh2 = tgt_boxes.split([2, 2], -1)
    xyxy_src_boxes = bbox_cxcywh_to_xyxy(src_boxes)
    if with_iou:
        assert iou_calculator, "iou calculator should not None."
        if tgt_boxes is None:
            tgt_boxes = src_boxes
            xyxy_tgt_boxes = xyxy_src_boxes
        else:
            xyxy_tgt_boxes = bbox_cxcywh_to_xyxy(tgt_boxes)
        occlusion_relation: torch.Tensor = iou_calculator(xyxy_src_boxes, xyxy_tgt_boxes)
        occlusion_relation = occlusion_relation.unsqueeze(-1).repeat(1,1,1,2)
    delta_xy = torch.abs(xy1.unsqueeze(-2) - xy2.unsqueeze(-3))
    if with_iou:
        delta_xy = torch.log(delta_xy * occlusion_relation / (wh1.unsqueeze(-2) + eps) + 1.0)
        delta_wh = torch.log((occlusion_relation + eps) * ((wh1.unsqueeze(-2) + eps) / (wh2.unsqueeze(-3) + eps))) # 在这里乘一个IoU的系数
    else:
        delta_xy = torch.log(delta_xy / (wh1.unsqueeze(-2) + eps) + 1.0)
        delta_wh = torch.log((wh1.unsqueeze(-2) + eps) / (wh2.unsqueeze(-3) + eps)) # 在这里乘一个IoU的系数
    pos_embed = torch.cat([delta_xy, delta_wh], -1)  # [batch_size, num_boxes1, num_boxes2, 4]

    return pos_embed

def occ_box_rel_encoding(src_bboxes, tgt_bboxes,eps = 1e-5):
    xy1, wh1 = src_bboxes.split([2, 2], -1)
    xy2, wh2 = tgt_bboxes.split([2, 2], -1)
    delta_xy = torch.abs(xy1.unsqueeze(-2) - xy2.unsqueeze(-3))
    delta_xy = torch.log(wh1.unsqueeze(-2) / (delta_xy + eps) + 1.0)
    delta_wh = torch.log((wh1.unsqueeze(-2) + eps) / (wh2.unsqueeze(-3) + eps))
    pos_embed = torch.cat([delta_xy, delta_wh], -1)
    return pos_embed

class OcclusionIoURelationEmbedding(nn.Module):
    
    def __init__(self, embed_dims = 256,
                 num_heads=8,       
                 temperature=10000.,
                 activation_layer=nn.ReLU,
                 scale: float = 2 * math.pi,
                 inplace=True):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.iou_calculator = TASK_UTILS.build(dict(type = 'BboxOverlaps2D'))
        self.pos_func = functools.partial(
            get_sine_pos_embed,
            num_pos_feats=embed_dims,
            temperature=temperature,
            scale=scale,
            exchange_xy=False,
        )
        self.pos_proj = Conv2dNormActivation(
            self.embed_dims * 4,
            num_heads,
            kernel_size=1,
            inplace=inplace,
            norm_layer=None,
            activation_layer=activation_layer,
        )
    def forward(self, 
                src_boxes: Tensor,
                tgt_boxes: Tensor = None):
       
        if tgt_boxes is None:
            tgt_boxes = src_boxes
        
        with torch.no_grad():
            pos_embed = occ_box_rel_encoding(src_boxes, tgt_boxes)
            pos_embed = self.pos_func(pos_embed).permute(0, 3, 1, 2)
        pos_embed = self.pos_proj(pos_embed)
        return pos_embed.clone()
