from typing import Optional
from mmengine.model import BaseModule
import torch
from mmdet.registry import MODELS
from torch import nn, Tensor
from torch.nn import functional as F
from mmdet.models.utils import multi_apply
from mmdet.models.layers import inverse_sigmoid

@MODELS.register_module()
class QueryProposal(nn.Module):

    def __init__(self, embed_dims: int = 256, 
                 num_queries:int = 900, 
                 num_classes:int = 1,
                 with_act: bool = False
                 ):
        
        super().__init__()
        self.topk = num_queries
        self.num_classes = num_classes

        self.conv_proposal_cls_logits = nn.Sequential(
            nn.Conv2d(embed_dims, embed_dims, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dims, num_classes + 1, kernel_size=1, stride=1, padding=0),
        )
    # @torch.no_grad()
    def compute_coordinates(self, x):
        h, w = x.size(2), x.size(3)
        y_loc = torch.linspace(0, 1, h, device=x.device)
        x_loc = torch.linspace(0, 1, w, device=x.device)
        y_loc, x_loc = torch.meshgrid(y_loc, x_loc)
        locations = torch.stack([x_loc, y_loc], 0).unsqueeze(0)
        return locations

    def seek_local_maximum(self, x, epsilon=1e-6):
        """
        inputs:
            x: torch.tensor, shape [b, c, h, w]
        return:
            torch.tensor, shape [b, c, h, w]
        """
        x_pad = F.pad(x, (1, 1, 1, 1), "constant", 0)
        # top, bottom, left, right, top-left, top-right, bottom-left, bottom-right
        maximum = (x >= x_pad[:, :, :-2, 1:-1]) & \
                  (x >= x_pad[:, :, 2:, 1:-1]) & \
                  (x >= x_pad[:, :, 1:-1, :-2]) & \
                  (x >= x_pad[:, :, 1:-1, 2:]) & \
                  (x >= x_pad[:, :, :-2, :-2]) & \
                  (x >= x_pad[:, :, :-2, 2:]) & \
                  (x >= x_pad[:, :, 2:, :-2]) & \
                  (x >= x_pad[:, :, 2:, 2:]) & \
                  (x >= epsilon)
        return maximum.to(x)
    
    def forward(self, x, mask, shape=None, with_topk = True):
        """
        
        Returns:
            topk_proposals (Tensor): 筛选出来的query， [bs, num_query, embed_dim]
            topk_locations (Tensor): 筛选出来的query在特征图中的位置,值在[0,1], 用于计算定位损失，计算预测点与gt_bbox[:2]的L1距离
            proposal_cls_logits (Tensor): 筛选出来的query对应的分类分数，计算损失时需要先softmax(-1)
        """
        # TODO: 拿到对应feature map的mask
        proposal_cls_logits = self.conv_proposal_cls_logits(x)  # b, c, h, w

        if with_topk:

            proposal_cls_probs = proposal_cls_logits.softmax(dim=1)  # b, c, h, w
            proposal_cls_one_hot = F.one_hot(proposal_cls_probs[:, :-1, :, :].max(1)[1],
                                            num_classes=self.num_classes + 1).permute(0, 3, 1, 2)  # b, c, h, w
            proposal_cls_probs = proposal_cls_probs.mul(proposal_cls_one_hot)
            proposal_local_maximum_map = self.seek_local_maximum(proposal_cls_probs)  # b, c, h, w
            proposal_cls_probs = proposal_cls_probs + proposal_local_maximum_map  # b, c, h, w

            # top-k indices
            # 不能再mask==true的位置上取topk
            if mask is not None:
                
                proposal_cls_probs.masked_fill_(mask == True, float('-inf'))
            topk_indices = torch.topk(proposal_cls_probs[:, :-1, :, :].flatten(2).max(1)[0], self.topk, dim=1)[1]  # b, q
            topk_indices = topk_indices.unsqueeze(1)  # b, 1, q

            # topk queries
            topk_proposals = torch.gather(x.flatten(2), dim=2, index=topk_indices.repeat(1, x.shape[1], 1))  # b, c, q
            # pos_embeddings = pos_embeddings.repeat(x.shape[0], 1, 1, 1).flatten(2)
            if self.training:
                locations = self.compute_coordinates(x).repeat(x.shape[0], 1, 1, 1)
                topk_locations = torch.gather(
                    locations.flatten(2), dim=2, index=topk_indices.repeat(1, locations.shape[1], 1)
                )
                topk_locations = topk_locations.transpose(-1, -2)  # b, q, 2
            else:
                topk_locations = None

            # similarity_topk_proposals = self.out_linear(torch.cat([topk_proposals, self.auto_encoder(topk_proposals)], dim=i))

            return topk_proposals, topk_indices, topk_locations, proposal_cls_logits
        else:
            return proposal_cls_logits
    
    

@MODELS.register_module()
class QueryProposalV2(nn.Module):

    def __init__(self, embed_dims: int = 256, 
                 num_queries:int = 900, 
                 num_classes:int = 1,
                 with_act: bool = False
                 ):
        
        super().__init__()
        self.topk = num_queries
        self.num_classes = num_classes

        self.conv_proposal_cls_logits = nn.Sequential(
            nn.Conv2d(embed_dims, embed_dims, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dims, num_classes, kernel_size=1, stride=1, padding=0),
        )
        
    def forward(self, x):
        """
        直接经过conv既可以
        Returns:
            topk_proposals (Tensor): 筛选出来的query， [bs, num_query, embed_dim]
            topk_locations (Tensor): 筛选出来的query在特征图中的位置,值在[0,1], 用于计算定位损失，计算预测点与gt_bbox[:2]的L1距离
            proposal_cls_logits (Tensor): 筛选出来的query对应的分类分数，计算损失时需要先softmax(-1)
        """
        # TODO: 拿到对应feature map的mask
        proposal_cls_logits = self.conv_proposal_cls_logits(x)  # b, c, h, w
        return proposal_cls_logits
    
    
    
@MODELS.register_module()
class HybridQueryProposal(nn.Module):

    def __init__(self, 
                 embed_dims: int = 256, 
                 num_queries:int = 900, 
                 num_classes:int = 1,
                 with_act: bool = False
                ):
        
        super().__init__()
        self.topk = num_queries
        self.num_classes = num_classes
        self.embed_dims = embed_dims
        self.conv_proposal_cls_logits = nn.Sequential(
            nn.Conv2d(embed_dims, embed_dims, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dims, num_classes, kernel_size=1, stride=1, padding=0),
        )
        self.reg_branch = nn.Sequential(
            nn.Conv2d(embed_dims, embed_dims, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dims, 4, kernel_size=1, stride=1, padding=0),
        )
    def compute_coordinates(self, x):
        h, w = x.size(2), x.size(3)
        y_loc = torch.linspace(0, 1, h, device=x.device)
        x_loc = torch.linspace(0, 1, w, device=x.device)
        y_loc, x_loc = torch.meshgrid(y_loc, x_loc)
        locations = torch.stack([x_loc, y_loc], 0).unsqueeze(0)
        return locations
    
    def gen_heatmap_output_proposals(self, memory, memory_mask):
        bs = memory.size(0)
        HW = memory.shape[-2:]
        H, W = memory.shape[-2:]
        if memory_mask is not None:
            mask_flatten_ = memory_mask.view(
                    bs, H, W, 1)
            valid_H = torch.sum(~mask_flatten_[:, :, 0, 0],
                                1).unsqueeze(-1)
            valid_W = torch.sum(~mask_flatten_[:, 0, :, 0],
                                1).unsqueeze(-1)
            scale = torch.cat([valid_W, valid_H], 1).view(bs, 1, 1, 2)
        else:
            if not isinstance(HW, torch.Tensor):
                HW = memory.new_tensor(HW)
            scale = HW.unsqueeze(0).flip(dims=[0, 1]).view(1, 1, 1, 2)
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(
                0, H - 1, H, dtype=torch.float32, device=memory.device),
            torch.linspace(
                0, W - 1, W, dtype=torch.float32, device=memory.device))
        grid = torch.cat([grid_x.unsqueeze(-1), grid_y.unsqueeze(-1)], -1)
        grid = (grid.unsqueeze(0).expand(bs, -1, -1, -1) + 0.5) / scale
        wh = torch.ones_like(grid) * 0.05 * 2.0
        output_proposals = torch.cat((grid, wh), -1).view(bs, -1, 4)
        
        # do not use `all` to make it exportable to onnx
        output_proposals_valid = (
            (output_proposals > 0.01) & (output_proposals < 0.99)).sum(
                -1, keepdim=True) == output_proposals.shape[-1]
            
        # inverse_sigmoid
        output_proposals = torch.log(output_proposals / (1 - output_proposals))

        if memory_mask is not None:
            output_proposals = output_proposals.masked_fill(
                memory_mask.unsqueeze(-1), float('inf'))
        output_proposals = output_proposals.masked_fill(
            ~output_proposals_valid, float('inf'))
        # output_proposals = output_proposals.reshape(bs, H, W, 4)
        output_memory = memory
        if memory_mask is not None:
            output_memory = output_memory.masked_fill(
               memory_mask.reshape(bs, H, W).unsqueeze(1), float(0))
        output_memory = output_memory.masked_fill(~output_proposals_valid.permute(0,2,1).reshape(bs, 1, H,W),
                                                  float(0))
        return output_memory, output_proposals
    def forward(self, x, mask, shape=None, with_topk = True):
        """
        
        Returns:
            topk_proposals (Tensor): 筛选出来的query， [bs, num_query, embed_dim]
            topk_locations (Tensor): 筛选出来的query在特征图中的位置,值在[0,1], 用于计算定位损失，计算预测点与gt_bbox[:2]的L1距离
            proposal_cls_logits (Tensor): 筛选出来的query对应的分类分数，计算损失时需要先softmax(-1)
        """
        x, heatmap_output_proposals = self.gen_heatmap_output_proposals(x, mask)
        # TODO: 拿到对应feature map的mask
        proposal_cls_logits = self.conv_proposal_cls_logits(x)  # b, c, h, w

        topk_indices = torch.topk(proposal_cls_logits.permute(0,2,3,1).reshape(x.shape[0],-1,1).max(-1)[0], self.topk, dim=1)[1]  # b, q
        topk_indices = topk_indices.unsqueeze(1)  # b, 1, q

        # topk queries
        topk_proposals = torch.gather(x.flatten(2), dim=2, index=topk_indices.repeat(1, x.shape[1], 1))  # b, c, q
        
        enc_outputs_coord_unact = self.reg_branch(x).permute(0,2,3,1).reshape(x.shape[0], -1, 4) + heatmap_output_proposals
        topk_coords_unact = torch.gather(
            enc_outputs_coord_unact, 1,
            topk_indices.transpose(1,2).repeat(1, 1, 4)
        )
        
        heatmap_meta = dict(
            num_heatmap_queries=self.topk)
        topk_proposals = topk_proposals.transpose(1,2)
        return topk_proposals, topk_coords_unact, proposal_cls_logits, heatmap_meta

@MODELS.register_module()
class OcclusionQueryProposal(nn.Module):

    
    def __init__(self, 
                 embed_dims: int = 256, 
                 num_queries:int = 900, 
                 num_classes:int = 1,
                 with_act: bool = False
                ):
        
        super().__init__()
        self.topk = num_queries
        self.num_classes = num_classes
        self.embed_dims = embed_dims
        self.conv_proposal_cls_logits = nn.Sequential(
            nn.Conv2d(embed_dims, embed_dims, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dims, num_classes, kernel_size=1, stride=1, padding=0),
        )
    def compute_coordinates(self, x):
        h, w = x.size(2), x.size(3)
        y_loc = torch.linspace(0, 1, h, device=x.device)
        x_loc = torch.linspace(0, 1, w, device=x.device)
        y_loc, x_loc = torch.meshgrid(y_loc, x_loc)
        locations = torch.stack([x_loc, y_loc], 0).unsqueeze(0)
        return locations
    
    def gen_heatmap_output_proposals(self, memory, memory_mask):
        bs = memory.size(0)
        HW = memory.shape[-2:]
        H, W = memory.shape[-2:]
        if memory_mask is not None:
            mask_flatten_ = memory_mask.view(
                    bs, H, W, 1)
            valid_H = torch.sum(~mask_flatten_[:, :, 0, 0],
                                1).unsqueeze(-1)
            valid_W = torch.sum(~mask_flatten_[:, 0, :, 0],
                                1).unsqueeze(-1)
            scale = torch.cat([valid_W, valid_H], 1).view(bs, 1, 1, 2)
        else:
            if not isinstance(HW, torch.Tensor):
                HW = memory.new_tensor(HW)
            scale = HW.unsqueeze(0).flip(dims=[0, 1]).view(1, 1, 1, 2)
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(
                0, H - 1, H, dtype=torch.float32, device=memory.device),
            torch.linspace(
                0, W - 1, W, dtype=torch.float32, device=memory.device))
        grid = torch.cat([grid_x.unsqueeze(-1), grid_y.unsqueeze(-1)], -1)
        grid = (grid.unsqueeze(0).expand(bs, -1, -1, -1) + 0.5) / scale
        wh = torch.ones_like(grid) * 0.05 * 2.0
        output_proposals = torch.cat((grid, wh), -1).view(bs, -1, 4)
        
        # do not use `all` to make it exportable to onnx
        output_proposals_valid = (
            (output_proposals > 0.01) & (output_proposals < 0.99)).sum(
                -1, keepdim=True) == output_proposals.shape[-1]
            
        # inverse_sigmoid
        output_proposals = torch.log(output_proposals / (1 - output_proposals))

        if memory_mask is not None:
            output_proposals = output_proposals.masked_fill(
                memory_mask.unsqueeze(-1), float('inf'))
        output_proposals = output_proposals.masked_fill(
            ~output_proposals_valid, float('inf'))
        # output_proposals = output_proposals.reshape(bs, H, W, 4)
        output_memory = memory
        if memory_mask is not None:
            output_memory = output_memory.masked_fill(
               memory_mask.reshape(bs, H, W).unsqueeze(1), float(0))
        output_memory = output_memory.masked_fill(~output_proposals_valid.permute(0,2,1).reshape(bs, 1, H,W),
                                                  float(0))
        return output_memory, output_proposals
    def forward(self, x, mask, reg_branch):
        """
        
        Returns:
            topk_proposals (Tensor): 筛选出来的query， [bs, num_query, embed_dim]
            topk_locations (Tensor): 筛选出来的query在特征图中的位置,值在[0,1], 用于计算定位损失，计算预测点与gt_bbox[:2]的L1距离
            proposal_cls_logits (Tensor): 筛选出来的query对应的分类分数，计算损失时需要先softmax(-1)
        """
        x, heatmap_output_proposals = self.gen_heatmap_output_proposals(x, mask)
        # TODO: 拿到对应feature map的mask
        proposal_cls_logits = self.conv_proposal_cls_logits(x)  # b, c, h, w

        topk_indices = torch.topk(proposal_cls_logits.permute(0,2,3,1).reshape(x.shape[0],-1,1).max(-1)[0], self.topk, dim=1)[1]  # b, q
        topk_indices = topk_indices.unsqueeze(1)  # b, 1, q

        # topk queries
        topk_proposals = torch.gather(x.flatten(2), dim=2, index=topk_indices.repeat(1, x.shape[1], 1))  # b, c, q
        
        enc_outputs_coord_unact = reg_branch(x.flatten(2).transpose(1,2)) + heatmap_output_proposals
        topk_coords_unact = torch.gather(
            enc_outputs_coord_unact, 1,
            topk_indices.transpose(1,2).repeat(1, 1, 4)
        )
        
        heatmap_meta = dict(
            num_heatmap_queries=self.topk)
        topk_proposals = topk_proposals.transpose(1,2)
        return topk_proposals, topk_coords_unact, proposal_cls_logits, heatmap_meta
