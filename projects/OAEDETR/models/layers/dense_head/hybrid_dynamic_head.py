# 混合动态query头
from typing import Dict, List, Tuple
import torch
from torch import Tensor
from typing import Dict, List
from mmdet.utils import ConfigType
import torch
from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures import SampleList
from mmdet.utils import InstanceList, OptInstanceList
from mmdet.registry import MODELS
from mmdet.structures import SampleList
from mmdet.utils import InstanceList, OptInstanceList
from mmdet.models import DeformableDETRHead
from mmdet.models.dense_heads import DINOHead
from mmdet.models.utils import gen_gaussian_target, gaussian_radius, multi_apply
from mmengine.structures import InstanceData



@MODELS.register_module()
class HybridDynamicDINOHead(DINOHead):
    r"""Head of the DINO: DETR with Improved DeNoising Anchor Boxes
    for End-to-End Object Detection

    Code is modified from the `official github repo
    <https://github.com/IDEA-Research/DINO>`_.

    More details can be found in the `paper
    <https://arxiv.org/abs/2203.03605>`_ .
    """


    def __init__(self,
                 *args,
                loss_heatmap: ConfigType = dict(
                    type='GaussianFocalLoss',
                    pos_weight=0.25,
                    neg_weight=0.75,
                    loss_weight=1.0),
                occlusion_threshold = 0.35,
                num_occlusion_queries = 150,
                 **kwargs) -> None:
        

        super().__init__(*args, **kwargs)
        self.heatmap_loss = MODELS.build(loss_heatmap)
        self.occlusion_threshold = occlusion_threshold
        self.num_occlusion_queries = num_occlusion_queries
    def loss(self, hidden_states: Tensor, references: List[Tensor],
             enc_outputs_class: Tensor, enc_outputs_coord: Tensor,
             batch_data_samples: SampleList, dn_meta: Dict[str, int],
             heatmap_mate: Dict[str,int],
            proposal_cls_logits = None) -> dict:
        """Perform forward propagation and loss calculation of the detection
        head on the queries of the upstream network.

        Args:
            hidden_states (Tensor): Hidden states output from each decoder
                layer, has shape (num_decoder_layers, bs, num_queries_total,
                dim), where `num_queries_total` is the sum of
                `num_denoising_queries` and `num_matching_queries` when
                `self.training` is `True`, else `num_matching_queries`.
            references (list[Tensor]): List of the reference from the decoder.
                The first reference is the `init_reference` (initial) and the
                other num_decoder_layers(6) references are `inter_references`
                (intermediate). The `init_reference` has shape (bs,
                num_queries_total, 4) and each `inter_reference` has shape
                (bs, num_queries, 4) with the last dimension arranged as
                (cx, cy, w, h).
            enc_outputs_class (Tensor): The score of each point on encode
                feature map, has shape (bs, num_feat_points, cls_out_channels).
            enc_outputs_coord (Tensor): The proposal generate from the
                encode feature map, has shape (bs, num_feat_points, 4) with the
                last dimension arranged as (cx, cy, w, h).
            batch_data_samples (list[:obj:`DetDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance`, `gt_panoptic_seg` and `gt_sem_seg`.
            dn_meta (Dict[str, int]): The dictionary saves information about
              group collation, including 'num_denoising_queries' and
              'num_denoising_groups'. It will be used for split outputs of
              denoising and matching parts and loss calculation.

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
                              batch_gt_instances, batch_img_metas, dn_meta, heatmap_mate, proposal_cls_logits)
        losses = self.loss_by_feat(*loss_inputs)
        return losses

    def loss_by_feat(
        self,
        all_layers_cls_scores: Tensor,
        all_layers_bbox_preds: Tensor,
        enc_cls_scores: Tensor,
        enc_bbox_preds: Tensor,
        batch_gt_instances: InstanceList,
        batch_img_metas: List[dict],
        dn_meta: Dict[str, int],
        heatmap_meta: Dict[str, int],
        proposal_cls_logits = None,
        batch_gt_instances_ignore: OptInstanceList = None
    ) -> Dict[str, Tensor]:
        """Loss function.

        Args:
            all_layers_cls_scores (Tensor): Classification scores of all
                decoder layers, has shape (num_decoder_layers, bs,
                num_queries_total, cls_out_channels), where
                `num_queries_total` is the sum of `num_denoising_queries`
                and `num_matching_queries`.
            all_layers_bbox_preds (Tensor): Regression outputs of all decoder
                layers. Each is a 4D-tensor with normalized coordinate format
                (cx, cy, w, h) and has shape (num_decoder_layers, bs,
                num_queries_total, 4).
            enc_cls_scores (Tensor): The score of each point on encode
                feature map, has shape (bs, num_feat_points, cls_out_channels).
            enc_bbox_preds (Tensor): The proposal generate from the encode
                feature map, has shape (bs, num_feat_points, 4) with the last
                dimension arranged as (cx, cy, w, h).
            batch_gt_instances (list[:obj:`InstanceData`]): Batch of
                gt_instance. It usually includes ``bboxes`` and ``labels``
                attributes.
            batch_img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.
            dn_meta (Dict[str, int]): The dictionary saves information about
                group collation, including 'num_denoising_queries' and
                'num_denoising_groups'. It will be used for split outputs of
                denoising and matching parts and loss calculation.
            batch_gt_instances_ignore (list[:obj:`InstanceData`], optional):
                Batch of gt_instances_ignore. It includes ``bboxes`` attribute
                data that is ignored during training and testing.
                Defaults to None.

        Returns:
            dict[str, Tensor]: A dictionary of loss components.
        """
        # extract denoising and matching part of outputs
        (all_layers_matching_cls_scores, all_layers_matching_bbox_preds,
         all_layers_denoising_cls_scores, all_layers_denoising_bbox_preds) = \
            self.split_outputs(
                all_layers_cls_scores, all_layers_bbox_preds, dn_meta)

        loss_dict = super(DeformableDETRHead, self).loss_by_feat(
            all_layers_matching_cls_scores, all_layers_matching_bbox_preds,
            batch_gt_instances, batch_img_metas, batch_gt_instances_ignore)
        # NOTE DETRHead.loss_by_feat but not DeformableDETRHead.loss_by_feat
        # is called, because the encoder loss calculations are different
        # between DINO and DeformableDETR.
        
        
        # 计算定位损失和分类损失
        if proposal_cls_logits is not None:
            
            heatmap_loss_cls = self.loss_heatmap(proposal_cls_logits, batch_gt_instances, batch_img_metas)
            loss_dict.update(heatmap_loss_cls)
        # occ_loss_dict = self.loss_occlusion_query(all_layers_cls_scores, all_layers_bbox_preds, batch_gt_instances, batch_img_metas, None)
        # loss_dict.update(occ_loss_dict)
        # loss of proposal generated from encode feature map.
        if enc_cls_scores is not None:
            # NOTE The enc_loss calculation of the DINO is
            # different from that of Deformable DETR.
            enc_loss_cls, enc_losses_bbox, enc_losses_iou = \
                self.loss_by_feat_single(
                    enc_cls_scores, enc_bbox_preds,
                    batch_gt_instances=batch_gt_instances,
                    batch_img_metas=batch_img_metas)
            loss_dict['enc_loss_cls'] = enc_loss_cls
            loss_dict['enc_loss_bbox'] = enc_losses_bbox
            loss_dict['enc_loss_iou'] = enc_losses_iou

        if all_layers_denoising_cls_scores is not None:
            # calculate denoising loss from all decoder layers
            dn_losses_cls, dn_losses_bbox, dn_losses_iou = self.loss_dn(
                all_layers_denoising_cls_scores,
                all_layers_denoising_bbox_preds,
                batch_gt_instances=batch_gt_instances,
                batch_img_metas=batch_img_metas,
                dn_meta=dn_meta)
            # collate denoising loss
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


    def loss_heatmap(self, 
                     proposal_cls_logits,
                     batch_gt_instances: InstanceList, batch_img_metas):
        gt_bboxes = [ instance.bboxes for instance in batch_gt_instances]
        gt_labels = [ instance.labels for instance in batch_gt_instances]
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
        losses[f'hp.cls_loss'] =  loss_center_heatmap
        return losses
    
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
    def loss_occlusion_query(self, 
                             all_layers_cls_scores,
                             all_layers_bbox_preds,
                             batch_gt_instances,
                             batch_img_metas,
                             batch_gt_instances_ignore):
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
            occlusion_gt_indics = torch.nonzero(occlusion_percent >= self.occlusion_threshold).squeeze(1)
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
        