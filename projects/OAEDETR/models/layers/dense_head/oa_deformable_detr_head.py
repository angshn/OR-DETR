# 混合动态query头
from typing import Dict, List, Tuple
import copy
from torch import Tensor
from typing import Dict, List
from mmdet.utils import ConfigType
import torch

from mmdet.registry import TASK_UTILS
from mmdet.registry import MODELS
from mmdet.structures import SampleList
from mmdet.utils import InstanceList, OptInstanceList
from mmdet.models import DeformableDETRHead, DETRHead
from mmdet.models.dense_heads import DeformableDETRHead
from mmdet.models.utils import gen_gaussian_target, gaussian_radius, multi_apply
from torch import nn
from torch.nn import Linear
from mmengine.structures import InstanceData


@MODELS.register_module()
class OaDeformableDETRHead(DeformableDETRHead):
    def __init__(self,
                 *args,
                 occlusion_threshold = 0.35,
                 num_occlusion_queries = 150,
                loss_heatmap: ConfigType = dict(
                    type='GaussianFocalLoss',
                    pos_weight=0.25,
                    neg_weight=0.75,
                    loss_weight=1.0),
                 **kwargs) -> None:
        

        super().__init__(*args, **kwargs)
        self.heatmap_loss = MODELS.build(loss_heatmap)
        self.occlusion_threshold = occlusion_threshold
        self.num_occlusion_queries = num_occlusion_queries
        
    def _init_layers(self) -> None:
        """Initialize classification branch and regression branch of head."""
        fc_cls = Linear(self.embed_dims, self.cls_out_channels)
        reg_branch = []
        for _ in range(self.num_reg_fcs):
            reg_branch.append(Linear(self.embed_dims, self.embed_dims))
            reg_branch.append(nn.ReLU())
        reg_branch.append(Linear(self.embed_dims, 4))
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
        self.iou_calculator = TASK_UTILS.build(dict(type = 'BboxOverlaps2D'))
    def loss(self, hidden_states: Tensor, references: List[Tensor],
             enc_outputs_class: Tensor, enc_outputs_coord: Tensor,
             batch_data_samples: SampleList, proposal_cls_logits = None) -> dict:
        """Perform forward propagation and loss calculation of the detection
        head on the queries of the upstream network.

        Args:
            hidden_states (Tensor): Hidden states output from each decoder
                layer, has shape (num_decoder_layers, num_queries, bs, dim).
            references (list[Tensor]): List of the reference from the decoder.
                The first reference is the `init_reference` (initial) and the
                other num_decoder_layers(6) references are `inter_references`
                (intermediate). The `init_reference` has shape (bs,
                num_queries, 4) when `as_two_stage` of the detector is `True`,
                otherwise (bs, num_queries, 2). Each `inter_reference` has
                shape (bs, num_queries, 4) when `with_box_refine` of the
                detector is `True`, otherwise (bs, num_queries, 2). The
                coordinates are arranged as (cx, cy) when the last dimension is
                2, and (cx, cy, w, h) when it is 4.
            enc_outputs_class (Tensor): The score of each point on encode
                feature map, has shape (bs, num_feat_points, cls_out_channels).
                Only when `as_two_stage` is `True` it would be passed in,
                otherwise it would be `None`.
            enc_outputs_coord (Tensor): The proposal generate from the encode
                feature map, has shape (bs, num_feat_points, 4) with the last
                dimension arranged as (cx, cy, w, h). Only when `as_two_stage`
                is `True` it would be passed in, otherwise it would be `None`.
            batch_data_samples (list[:obj:`DetDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance`, `gt_panoptic_seg` and `gt_sem_seg`.

        Returns:
            dict: A dictionary of loss components.
        """
        batch_gt_instances = []
        batch_img_metas = []
        for data_sample in batch_data_samples:
            batch_img_metas.append(data_sample.metainfo)
            batch_gt_instances.append(data_sample.gt_instances)

        outs = self(hidden_states, references)
        loss_inputs = outs + (enc_outputs_class, enc_outputs_coord,
                              batch_gt_instances, batch_img_metas, proposal_cls_logits)
        losses = self.loss_by_feat(*loss_inputs)
        return losses
    
    def _get_occlusion_gt_bboxes(self, bboxes):
        iou = self.iou_calculator(bboxes, bboxes)
        
        iou = iou - torch.eye(iou.shape[0],device=bboxes.device)
        return torch.nonzero(iou >= self.occlusion_threshold, as_tuple=True)[0]
    def get_heatmap_targets(self,
                            gt_bboxes: List[Tensor],
                            gt_labels: List[Tensor],
                            feat_shape: tuple,
                            img_shape: tuple):
        img_h, img_w = img_shape[:2]
        bs, _, feat_h, feat_w = feat_shape

        width_ratio = float(feat_w / img_w)
        height_ratio = float(feat_h / img_h)

        center_heatmap_target = gt_bboxes[-1].new_zeros(
            [bs, self.num_classes, feat_h, feat_w])
        for batch_id in range(bs):
            gt_bbox = gt_bboxes[batch_id]
            gt_label = gt_labels[batch_id]
            center_x = (gt_bbox[:, [0]] + gt_bbox[:, [2]]) * width_ratio / 2
            center_y = (gt_bbox[:, [1]] + gt_bbox[:, [3]]) * height_ratio / 2
            gt_centers = torch.cat((center_x, center_y), dim=1)

            for j, ct in enumerate(gt_centers):
                ctx_int, cty_int = ct.int()
                scale_box_h = (gt_bbox[j][3] - gt_bbox[j][1]) * height_ratio
                scale_box_w = (gt_bbox[j][2] - gt_bbox[j][0]) * width_ratio
                radius = gaussian_radius([scale_box_h, scale_box_w],
                                         min_overlap=0.3)
                radius = max(0, int(radius))
                ind = gt_label[j]
                gen_gaussian_target(center_heatmap_target[batch_id, ind],
                                    [ctx_int, cty_int], radius)



        avg_factor = max(1, center_heatmap_target.eq(1).sum())
        target_result = dict(
            center_heatmap_target=center_heatmap_target,
            # wh_target=wh_target,
            # offset_target=offset_target,
            # wh_offset_target_weight=wh_offset_target_weight
            )
        return target_result, avg_factor

    def loss_heatmap(self, 
                     proposal_cls_logits,
                     batch_gt_instances: InstanceList, batch_img_metas):
        
        # 只保留那些和其他gtbox iou大于0.5的gt_bboxes

        gt_bboxes = [ instance.bboxes[self._get_occlusion_gt_bboxes(instance.bboxes)] for instance in batch_gt_instances]
        gt_labels = [ instance.labels[self._get_occlusion_gt_bboxes(instance.bboxes)] for instance in batch_gt_instances]

        # torch.Size([2, 80, 144, 192])
        img_shape = batch_img_metas[0]['batch_input_shape']
        target_result, avg_factor = self.get_heatmap_targets(gt_bboxes, gt_labels,
                                                            proposal_cls_logits.shape,
                                                            img_shape)
        center_heatmap_target = target_result['center_heatmap_target']
        preds = proposal_cls_logits.sigmoid()
        loss_center_heatmap = self.heatmap_loss(
            preds, center_heatmap_target, avg_factor=avg_factor)
        losses = dict()
        losses[f'heatmap.cls_loss'] =  loss_center_heatmap
        return losses
    def loss_by_feat(
        self,
        all_layers_cls_scores: Tensor,
        all_layers_bbox_preds: Tensor,
        enc_cls_scores: Tensor,
        enc_bbox_preds: Tensor,
        batch_gt_instances: InstanceList,
        batch_img_metas: List[dict],
        proposal_cls_logits = None,
        batch_gt_instances_ignore: OptInstanceList = None

    ) -> Dict[str, Tensor]:
        """Loss function.

        Args:
            all_layers_cls_scores (Tensor): Classification scores of all
                decoder layers, has shape (num_decoder_layers, bs, num_queries,
                cls_out_channels).
            all_layers_bbox_preds (Tensor): Regression outputs of all decoder
                layers. Each is a 4D-tensor with normalized coordinate format
                (cx, cy, w, h) and has shape (num_decoder_layers, bs,
                num_queries, 4) with the last dimension arranged as
                (cx, cy, w, h).
            enc_cls_scores (Tensor): The score of each point on encode
                feature map, has shape (bs, num_feat_points, cls_out_channels).
                Only when `as_two_stage` is `True` it would be passes in,
                otherwise, it would be `None`.
            enc_bbox_preds (Tensor): The proposal generate from the encode
                feature map, has shape (bs, num_feat_points, 4) with the last
                dimension arranged as (cx, cy, w, h). Only when `as_two_stage`
                is `True` it would be passed in, otherwise it would be `None`.
            batch_gt_instances (list[:obj:`InstanceData`]): Batch of
                gt_instance. It usually includes ``bboxes`` and ``labels``
                attributes.
            batch_img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.
            batch_gt_instances_ignore (list[:obj:`InstanceData`], optional):
                Batch of gt_instances_ignore. It includes ``bboxes`` attribute
                data that is ignored during training and testing.
                Defaults to None.

        Returns:
            dict[str, Tensor]: A dictionary of loss components.
        """
        # TODO: 将普通的box和遮挡query分开，单独算一份遮挡query的loss

        loss_dict = super().loss_by_feat(all_layers_cls_scores,
                                         all_layers_bbox_preds,
                                         enc_cls_scores,
                                         enc_bbox_preds,
                                         batch_gt_instances, batch_img_metas,
                                         batch_gt_instances_ignore)
        if proposal_cls_logits is not None:
            
            heatmap_loss_cls = self.loss_heatmap(proposal_cls_logits, batch_gt_instances, batch_img_metas)
            loss_dict.update(heatmap_loss_cls)
        # occ_loss_dict = self.loss_occlusion_query(all_layers_cls_scores, all_layers_bbox_preds, batch_gt_instances, batch_img_metas, None)
        # loss_dict.update(occ_loss_dict)
        return loss_dict
    def loss_occlusion_query(self, 
                             all_layers_cls_scores,
                             all_layers_bbox_preds,
                             batch_gt_instances,
                             batch_img_metas,
                             batch_gt_instances_ignore):
        occlusion_threshold = 0.35
        # 保留可见区域小于0.35的gt_bboxes
        all_layers_occ_cls_scores = all_layers_cls_scores[:, :self.num_occlusion_queries, :]
        all_layers_occ_bbox_preds = all_layers_bbox_preds[:, :self.num_occlusion_queries, :]
        occ_batch_gt_instances = []
        for img_meta,gt_instance in zip(batch_img_metas, batch_gt_instances):
            w,h = img_meta['img_shape']
            gt_bboxes = gt_instance.bboxes
            gt_labels = gt_instance.labels
            gt_vis_bboxes = gt_instance.vis_bboxes
            area1 = (gt_bboxes[..., 2] - gt_bboxes[..., 0]) * (gt_bboxes[..., 3] - gt_bboxes[..., 1])
            area2 = (gt_vis_bboxes[..., 2] - gt_vis_bboxes[..., 0]) * (
                gt_vis_bboxes[..., 3] - gt_vis_bboxes[..., 1])
            occlusion_percent = 1 - torch.clamp(area2 / area1 , 0, 1.)
            occlusion_gt_indics = torch.nonzero(occlusion_percent >= occlusion_threshold).squeeze(1)
            if len(occlusion_gt_indics) == 0:
                bboxes = torch.Tensor([0.,0.,1., 1.0]).to(gt_bboxes) * torch.Tensor([w,h,w,h]).to(gt_bboxes)
                labels = torch.Tensor([0]).to(gt_labels)
            else:
                bboxes=gt_bboxes[occlusion_gt_indics]
                labels = gt_labels[occlusion_gt_indics]
            occ_instance = InstanceData(bboxes=bboxes, labels = labels)
            occ_batch_gt_instances.append(occ_instance)
        loss_dict = super(DeformableDETRHead, self).loss_by_feat(all_layers_occ_cls_scores,
                                                     all_layers_occ_bbox_preds,
                                                     occ_batch_gt_instances,
                                                     batch_img_metas, 
                                                     batch_gt_instances_ignore)
        new_loss_dict = dict()
        for k,v in loss_dict.items():
            new_key = f'occ_{k}'
            new_loss_dict[new_key] = v
        return new_loss_dict
        