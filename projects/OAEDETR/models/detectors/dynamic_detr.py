
from typing import Dict, Optional, Tuple
import torch
from torch import Tensor, nn
from torch.nn.init import normal_
from mmdet.models.detectors import DeformableDETR
from mmdet.models.detectors.deformable_detr import MultiScaleDeformableAttention
from ..bricks import PositionRelationEmbedding, OcclusionIoURelationEmbedding
from mmdet.models.layers import  (DeformableDetrTransformerEncoder,
                      SinePositionalEncoding, CdnQueryGenerator, DeformableDetrTransformerDecoderLayer,DinoTransformerDecoder)
from ..layers.transformer import OAETransformerDecoder

from mmdet.registry import MODELS
from mmdet.structures import OptSampleList
from mmdet.utils import OptConfigType
from mmdet.structures.bbox import bbox_cxcywh_to_xyxy
from mmdet.utils import OptConfigType
from mmdet.models.layers.transformer.utils import MLP, coordinate_to_encoding, inverse_sigmoid
from mmdet.models.layers import (DeformableDetrTransformerDecoder)
from mmdet.registry import TASK_UTILS

@MODELS.register_module()
class Dynamic_Q_DETR(DeformableDETR):
    
    """
        遮挡可识别DETR：
            将query分为两组，一组为普通query，一组是遮挡可识别query（通过iou来计算self attention mask）
            
    """
    def __init__(self, *args, dn_cfg: OptConfigType = None,   
                 num_occlusion_queries = 500,
                 with_enc_feature_fuser = True,
                 with_cdn: bool = True,
                 with_query_enhance: bool = True,
                 with_heatmap: bool = True,
                 query_proposal_cfg = dict(
                    type = 'QueryProposalV2',
                    # num_queries = 500,
                    ), 
                 feature_fuser_cfg = dict(
                    type = 'LowLevelFeatureFuserV2',
                    num_layers = 4,
                ),**kwargs) -> None:
        self.query_proposal_cfg = query_proposal_cfg
        self.num_occlusion_queries = num_occlusion_queries
        self.with_enc_feature_fuser = with_enc_feature_fuser
        self.with_query_enhance = with_query_enhance
        self.with_heatmap = with_heatmap
        self.feature_fuser_cfg = feature_fuser_cfg
        super().__init__(*args, **kwargs)
        assert self.as_two_stage, 'as_two_stage must be True for DINO'
        assert self.with_box_refine, 'with_box_refine must be True for DINO'

        dn_cfg['num_classes'] = self.bbox_head.num_classes
        dn_cfg['embed_dims'] = self.embed_dims
        dn_cfg['num_matching_queries'] = self.num_queries
        self.dn_cfg = dn_cfg
        self.dn_query_generator = None
        self.with_cdn = with_cdn
        
        if with_cdn:
            self.dn_query_generator = CdnQueryGenerator(**dn_cfg)
        
        
        
    def _init_layers(self) -> None:
        """Initialize layers except for backbone, neck and bbox_head."""
        self.positional_encoding = SinePositionalEncoding(
            **self.positional_encoding)
        self.encoder = DeformableDetrTransformerEncoder(**self.encoder)
        self.decoder = DHTransformerDecoder(**self.decoder)
        self.embed_dims = self.encoder.embed_dims
        self.query_embedding = nn.Embedding(self.num_queries, self.embed_dims)
        num_feats = self.positional_encoding.num_feats
        assert num_feats * 2 == self.embed_dims, \
            f'embed_dims should be exactly 2 times of num_feats. ' \
            f'Found {self.embed_dims} and {num_feats}.'

        self.level_embed = nn.Parameter(
            torch.Tensor(self.num_feature_levels, self.embed_dims))
        self.memory_trans_fc = nn.Linear(self.embed_dims, self.embed_dims)
        self.memory_trans_norm = nn.LayerNorm(self.embed_dims)
        if self.with_heatmap:
            self.heatmap_predictor = MODELS.build(self.query_proposal_cfg)
        if self.with_enc_feature_fuser and self.with_heatmap:
            self.fuser = MODELS.build(self.feature_fuser_cfg)
        if self.with_query_enhance:

            self.query_augmentor = MODELS.build(dict(
                type='OcclusionDynamicQueryFuser',
                codebook='/home/syang/workspaces/mmdet/notebook/codeboke.pth'
            ))
    def pre_decoder(
        self,
        memory: Tensor,
        memory_mask: Tensor,
        spatial_shapes: Tensor,
        batch_data_samples: OptSampleList = None,
    ) -> Tuple[Dict]:
        """Prepare intermediate variables before entering Transformer decoder,
        such as `query`, `query_pos`, and `reference_points`.

        Args:
            memory (Tensor): The output embeddings of the Transformer encoder,
                has shape (bs, num_feat_points, dim).
            memory_mask (Tensor): ByteTensor, the padding mask of the memory,
                has shape (bs, num_feat_points). Will only be used when
                `as_two_stage` is `True`.
            spatial_shapes (Tensor): Spatial shapes of features in all levels.
                With shape (num_levels, 2), last dimension represents (h, w).
                Will only be used when `as_two_stage` is `True`.
            batch_data_samples (list[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.
                Defaults to None.

        Returns:
            tuple[dict]: The decoder_inputs_dict and head_inputs_dict.

            - decoder_inputs_dict (dict): The keyword dictionary args of
              `self.forward_decoder()`, which includes 'query', 'memory',
              `reference_points`, and `dn_mask`. The reference points of
              decoder input here are 4D boxes, although it has `points`
              in its name.
            - head_inputs_dict (dict): The keyword dictionary args of the
              bbox_head functions, which includes `topk_score`, `topk_coords`,
              and `dn_meta` when `self.training` is `True`, else is empty.
        """
        bs, _, c = memory.shape
        cls_out_features = self.bbox_head.cls_branches[
            self.decoder.num_layers].out_features

        output_memory, output_proposals = self.gen_encoder_output_proposals(
            memory, memory_mask, spatial_shapes)
        enc_outputs_class = self.bbox_head.cls_branches[
            self.decoder.num_layers](
                output_memory)
        enc_outputs_coord_unact = self.bbox_head.reg_branches[
            self.decoder.num_layers](output_memory) + output_proposals

        # NOTE The DINO selects top-k proposals according to scores of
        # multi-class classification, while DeformDETR, where the input
        # is `enc_outputs_class[..., 0]` selects according to scores of
        # binary classification.
        topk_indices = torch.topk(
            enc_outputs_class.max(-1)[0], k=self.num_queries, dim=1)[1]
        topk_score = torch.gather(
            enc_outputs_class, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, cls_out_features))
        topk_coords_unact = torch.gather(
            enc_outputs_coord_unact, 1,
            topk_indices.unsqueeze(-1).repeat(1, 1, 4))
        topk_coords = topk_coords_unact.sigmoid()
        topk_coords_unact = topk_coords_unact.detach()

        query = self.query_embedding.weight[:, None, :]
        query = query.repeat(1, bs, 1).transpose(0, 1)

        target_shape = spatial_shapes[1]
        pre = (spatial_shapes[:,0] * spatial_shapes[:,1])[:1].sum().item()
        if memory_mask is not None:
            h, w = target_shape
            inputs_mask = memory_mask[:,pre:pre+h*w].reshape(bs,h,w,1).permute(0,3,1,2)
        else:
            inputs_mask = None
        if self.with_heatmap:
            pre = (spatial_shapes[:,0] * spatial_shapes[:,1])[:1].sum().item()
            if self.with_enc_feature_fuser:
                presums = torch.cumsum(spatial_shapes[:,0] * spatial_shapes[:,1], dim=0)
                layer_memorys = []
                for i in range(presums.shape[0]-1):
                    layer_memory = memory[:,presums[i]:presums[i+1], :]
                    h, w = spatial_shapes[i + 1]
                    layer_memory = layer_memory.permute(0,2,1).reshape(bs, c, h,w).contiguous()
                    layer_memorys.append(layer_memory)
                query_generator_inputs = self.fuser(layer_memorys)
            else:
                # 取倒数第二层作为特征生成层
                h, w = spatial_shapes[1]
                query_generator_inputs = memory[:, pre:pre+h*w,:].reshape(bs,h,w,c).permute(0,3,1,2)
            proposal_cls_logits = self.heatmap_predictor(query_generator_inputs)
        else:
            proposal_cls_logits = None
        
        if self.training and self.with_cdn:
            # dn_label_query, dn_bbox_query, all_attn_mask, plain_attn_mask, occlusion_attn_mask, dn_meta = \
            dn_label_query, dn_bbox_query, attn_mask, dn_meta = \
                self.dn_query_generator(batch_data_samples)
            query = torch.cat([dn_label_query, query], dim=1)
            reference_points = torch.cat([dn_bbox_query, topk_coords_unact],
                                         dim=1)
        else:
            reference_points = topk_coords_unact
            dn_mask, dn_meta = None, None
            attn_mask = None
            occlusion_attn_mask = None
            # reference_points = topk_coords_unact
        reference_points = reference_points.sigmoid()

        decoder_inputs_dict = dict(
            query=query,
            memory=memory,
            reference_points=reference_points,
            dn_mask=attn_mask,
            dn_meta=dn_meta,
            )
        # NOTE DINO calculates encoder losses on scores and coordinates
        # of selected top-k encoder queries, while DeformDETR is of all
        # encoder queries.
        head_inputs_dict = dict(
            enc_outputs_class=topk_score,
            enc_outputs_coord=topk_coords,
            proposal_cls_logits=proposal_cls_logits,
            dn_meta=dn_meta,
            ) if self.training else dict(proposal_cls_logits=proposal_cls_logits)
        return decoder_inputs_dict, head_inputs_dict
    
    def forward_decoder(self,
                        query: Tensor,
                        memory: Tensor,
                        memory_mask: Tensor,
                        reference_points: Tensor,
                        spatial_shapes: Tensor,
                        level_start_index: Tensor,
                        valid_ratios: Tensor,
                        dn_mask: Optional[Tensor] = None,
                        dn_meta: Dict = None,
                        **kwargs) -> Dict:
        """Forward with Transformer decoder.

        The forward procedure of the transformer is defined as:
        'pre_transformer' -> 'encoder' -> 'pre_decoder' -> 'decoder'
        More details can be found at `TransformerDetector.forward_transformer`
        in `mmdet/detector/base_detr.py`.

        Args:
            query (Tensor): The queries of decoder inputs, has shape
                (bs, num_queries_total, dim), where `num_queries_total` is the
                sum of `num_denoising_queries` and `num_matching_queries` when
                `self.training` is `True`, else `num_matching_queries`.
            memory (Tensor): The output embeddings of the Transformer encoder,
                has shape (bs, num_feat_points, dim).
            memory_mask (Tensor): ByteTensor, the padding mask of the memory,
                has shape (bs, num_feat_points).
            reference_points (Tensor): The initial reference, has shape
                (bs, num_queries_total, 4) with the last dimension arranged as
                (cx, cy, w, h).
            spatial_shapes (Tensor): Spatial shapes of features in all levels,
                has shape (num_levels, 2), last dimension represents (h, w).
            level_start_index (Tensor): The start index of each level.
                A tensor has shape (num_levels, ) and can be represented
                as [0, h_0*w_0, h_0*w_0+h_1*w_1, ...].
            valid_ratios (Tensor): The ratios of the valid width and the valid
                height relative to the width and the height of features in all
                levels, has shape (bs, num_levels, 2).
            dn_mask (Tensor, optional): The attention mask to prevent
                information leakage from different denoising groups and
                matching parts, will be used as `self_attn_mask` of the
                `self.decoder`, has shape (num_queries_total,
                num_queries_total).
                It is `None` when `self.training` is `False`.

        Returns:
            dict: The dictionary of decoder outputs, which includes the
            `hidden_states` of the decoder output and `references` including
            the initial and intermediate reference_points.
        """
        # inter_states, references,occ_inter_states, occ_references = self.decoder(
        inter_states, references = self.decoder(
            query=query,
            value=memory,
            key_padding_mask=memory_mask,
            self_attn_mask=dn_mask,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            reg_branches=self.bbox_head.reg_branches,
            dn_meta=dn_meta,
            **kwargs)

        if len(query) == self.num_queries:
            # NOTE: This is to make sure label_embeding can be involved to
            # produce loss even if there is no denoising query (no ground truth
            # target in this GPU), otherwise, this will raise runtime error in
            # distributed training.
            inter_states[0] += \
                self.dn_query_generator.label_embedding.weight[0, 0] * 0.0

        decoder_outputs_dict = dict(
            hidden_states=inter_states, 
            references=list(references))
        return decoder_outputs_dict


    def init_weights(self) -> None:
        """Initialize weights for Transformer and other components."""
        super(DeformableDETR, self).init_weights()
        for coder in self.encoder, self.decoder:
            for p in coder.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)
        for m in self.modules():
            if isinstance(m, MultiScaleDeformableAttention):
                m.init_weights()
        nn.init.xavier_uniform_(self.memory_trans_fc.weight)
        nn.init.xavier_uniform_(self.query_embedding.weight)
        normal_(self.level_embed)

    def forward_transformer(
        self,
        img_feats: Tuple[Tensor],
        batch_data_samples: OptSampleList = None,
    ) -> Dict:
        """Forward process of Transformer.

        The forward procedure of the transformer is defined as:
        'pre_transformer' -> 'encoder' -> 'pre_decoder' -> 'decoder'
        More details can be found at `TransformerDetector.forward_transformer`
        in `mmdet/detector/base_detr.py`.
        The difference is that the ground truth in `batch_data_samples` is
        required for the `pre_decoder` to prepare the query of DINO.
        Additionally, DINO inherits the `pre_transformer` method and the
        `forward_encoder` method of DeformableDETR. More details about the
        two methods can be found in `mmdet/detector/deformable_detr.py`.

        Args:
            img_feats (tuple[Tensor]): Tuple of feature maps from neck. Each
                feature map has shape (bs, dim, H, W).
            batch_data_samples (list[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.
                Defaults to None.

        Returns:
            dict: The dictionary of bbox_head function inputs, which always
            includes the `hidden_states` of the decoder output and may contain
            `references` including the initial and intermediate references.
        """
        encoder_inputs_dict, decoder_inputs_dict = self.pre_transformer(
            img_feats, batch_data_samples)

        encoder_outputs_dict = self.forward_encoder(**encoder_inputs_dict)

        tmp_dec_in, head_inputs_dict = self.pre_decoder(
            **encoder_outputs_dict, batch_data_samples=batch_data_samples)
        decoder_inputs_dict.update(tmp_dec_in)

        decoder_outputs_dict = self.forward_decoder(**decoder_inputs_dict)
        head_inputs_dict.update(decoder_outputs_dict)
        return head_inputs_dict
    
    
class DHTransformerDecoder(DinoTransformerDecoder):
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
        self.layers = nn.ModuleList([
            DeformableDetrTransformerDecoderLayer(**self.layer_cfg)
            for _ in range(self.num_layers)
        ])
        self.embed_dims = self.layers[0].embed_dims

        self.ref_point_head = MLP(self.embed_dims * 2, self.embed_dims,
                                  self.embed_dims, 2)
        self.norm = nn.LayerNorm(self.embed_dims)

        self.occlusion_iou_relation_embedding = OcclusionIoURelationEmbedding(16, 8)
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
                src_boxes = tgt_boxes if lid >= 1 else reference_points
                tgt_boxes = new_reference_points
                xyxy_src_boxes = bbox_cxcywh_to_xyxy(src_boxes)
                xyxy_tgt_boxes = bbox_cxcywh_to_xyxy(tgt_boxes)
                occlusion_relation = self.occlusion_iou_relation_embedding(xyxy_src_boxes,xyxy_tgt_boxes).flatten(0, 1)
                if self_attn_mask is not None:
                    occlusion_relation.masked_fill_(self_attn_mask, float("-inf"))
        if self.return_intermediate:
            return torch.stack(intermediate), torch.stack(
                intermediate_reference_points)
        return query, reference_points