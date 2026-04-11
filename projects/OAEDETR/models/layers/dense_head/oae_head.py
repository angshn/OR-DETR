# Copyright (c) OpenMMLab. All rights reserved.
from typing import Dict, List, Tuple
import numpy as np
import torch
import os
from mmengine.structures import InstanceData
from torch import Tensor
import copy
from typing import Dict, List, Tuple
from mmdet.utils import ConfigType
import torch
import torch.nn as nn
from mmcv.cnn import Linear
from torch import Tensor
from mmdet.registry import TASK_UTILS
from mmdet.registry import MODELS
from mmdet.structures import SampleList
from mmdet.utils import InstanceList, OptInstanceList
from mmdet.registry import MODELS
from mmdet.structures import SampleList
from mmdet.structures.bbox import (
    bbox_cxcywh_to_xyxy,
    bbox_overlaps,
    bbox_xyxy_to_cxcywh,
)
import matplotlib.pyplot as plt
from mmdet.utils import InstanceList, OptInstanceList, reduce_mean
from mmdet.models.losses import QualityFocalLoss
from mmdet.models.utils import multi_apply
from mmdet.models import DeformableDETRHead
from mmdet.models.dense_heads import DINOHead
import torch.nn.functional as F

# from .utils import generate_full_heatmap
from mmdet.models.losses import FocalLoss
from mmdet.models.utils import gen_gaussian_target, gaussian_radius
from mmdet.models.layers.transformer.utils import (
    MLP,
    coordinate_to_encoding,
    inverse_sigmoid,
)
from mmengine.model import bias_init_with_prob, constant_init

from PIL import Image
@MODELS.register_module()
class OAEHead(DINOHead):
    r"""Head of the DINO: DETR with Improved DeNoising Anchor Boxes
    for End-to-End Object Detection

    Code is modified from the `official github repo
    <https://github.com/IDEA-Research/DINO>`_.

    More details can be found in the `paper
    <https://arxiv.org/abs/2203.03605>`_ .
    """

    def __init__(
        self,
        *args,
        loss_heatmap: ConfigType = dict(
            type="GaussianFocalLoss", pos_weight=0.25, neg_weight=0.75, loss_weight=1.0
        ),
        num_occlusion_queries=500,
        occlusion_threshold=0.2,
        num_occ_layer=3,
        k_one2many=2,
        need_o2m=False,
        show_heatmap = False,
        **kwargs,
    ) -> None:

        super().__init__(*args, **kwargs)
        self.heatmap_loss = MODELS.build(loss_heatmap)
        self.iou_calculator = TASK_UTILS.build(dict(type="BboxOverlaps2D"))
        self.occlusion_threshold = occlusion_threshold
        self.num_occ_layer = num_occ_layer
        self.num_occlusion_queries = num_occlusion_queries
        self.need_o2m = need_o2m
        self.k_one2many = k_one2many
        self.show_heatmap = show_heatmap
        # self._init_occ_layers()

    def _init_occ_layers(self):
        fc_cls = Linear(self.embed_dims, self.cls_out_channels)
        reg_branch = []
        for _ in range(self.num_reg_fcs):
            reg_branch.append(Linear(self.embed_dims, self.embed_dims))
            reg_branch.append(nn.ReLU())
        reg_branch.append(Linear(self.embed_dims, 4))
        reg_branch = nn.Sequential(*reg_branch)
        self.occ_cls_branches = nn.ModuleList(
            [copy.deepcopy(fc_cls) for _ in range(self.num_occ_layer)]
        )
        self.occ_reg_branches = nn.ModuleList(
            [copy.deepcopy(reg_branch) for _ in range(self.num_occ_layer)]
        )

        if self.loss_cls.use_sigmoid:
            bias_init = bias_init_with_prob(0.01)
            for m in self.occ_cls_branches:
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.constant_(m.bias, bias_init)
        for m in self.occ_cls_branches:
            constant_init(m, 0, bias=0)
        nn.init.constant_(self.occ_reg_branches[0][-1].bias.data[2:], -2.0)
        if self.as_two_stage:
            for m in self.occ_reg_branches:
                nn.init.constant_(m[-1].bias.data[2:], 0.0)

    def forward(
        self,
        hidden_states: Tensor,
        references: List[Tensor],
        # occ_hidden_states: Tensor,
        # occ_references: List[Tensor],
    ) -> Tuple[Tensor, Tensor]:
        """Forward function.

        Args:
            hidden_states (Tensor): Hidden states output from each decoder
                layer, has shape (num_decoder_layers, bs, num_queries, dim).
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

        Returns:
            tuple[Tensor]: results of head containing the following tensor.

            - all_layers_outputs_classes (Tensor): Outputs from the
              classification head, has shape (num_decoder_layers, bs,
              num_queries, cls_out_channels).
            - all_layers_outputs_coords (Tensor): Sigmoid outputs from the
              regression head with normalized coordinate format (cx, cy, w,
              h), has shape (num_decoder_layers, bs, num_queries, 4) with the
              last dimension arranged as (cx, cy, w, h).
        """
        all_layers_outputs_classes = []
        all_layers_outputs_coords = []
        for layer_id in range(hidden_states.shape[0]):
            reference = inverse_sigmoid(references[layer_id])
            # NOTE The last reference will not be used.
            hidden_state = hidden_states[layer_id]
            outputs_class = self.cls_branches[layer_id](hidden_state)
            tmp_reg_preds = self.reg_branches[layer_id](hidden_state)
            if reference.shape[-1] == 4:
                tmp_reg_preds += reference
            else:
                assert reference.shape[-1] == 2
                tmp_reg_preds[..., :2] += reference
            outputs_coord = tmp_reg_preds.sigmoid()
            all_layers_outputs_classes.append(outputs_class)
            all_layers_outputs_coords.append(outputs_coord)
        all_layers_outputs_classes = torch.stack(all_layers_outputs_classes)
        all_layers_outputs_coords = torch.stack(all_layers_outputs_coords)
        return (
            all_layers_outputs_classes,
            all_layers_outputs_coords,
        )

    def loss(
        self,
        hidden_states: Tensor,
        references: List[Tensor],
        enc_outputs_class: Tensor,
        enc_outputs_coord: Tensor,
        batch_data_samples: SampleList,
        dn_meta: Dict[str, int],
        proposal_cls_logits=None,
    ) -> dict:
        batch_gt_instances = []
        batch_img_metas = []
        for data_sample in batch_data_samples:
            batch_img_metas.append(data_sample.metainfo)
            batch_gt_instances.append(data_sample.gt_instances)

        outs = self(hidden_states, references)
        loss_inputs = outs + (
            enc_outputs_class,
            enc_outputs_coord,
            batch_gt_instances,
            batch_img_metas,
            dn_meta,
            proposal_cls_logits,
        )

        losses = self.loss_by_feat(*loss_inputs)
        return losses

    def loss_by_feat(
        self,
        all_layers_cls_scores: Tensor,
        all_layers_bbox_preds: Tensor,
        # occ_all_layers_cls_scores: Tensor,
        # occ_all_layers_bbox_preds: Tensor,
        enc_cls_scores: Tensor,
        enc_bbox_preds: Tensor,
        batch_gt_instances: InstanceList,
        batch_img_metas: List[dict],
        dn_meta: Dict[str, int],
        proposal_cls_logits=None,
        batch_gt_instances_ignore: OptInstanceList = None,
    ) -> Dict[str, Tensor]:
        outputs_classes_one2one = all_layers_cls_scores
        outputs_coords_one2one = all_layers_bbox_preds
        # hybrid-matching part

        # extract denoising and matching part of outputs
        (
            all_layers_matching_cls_scores,
            all_layers_matching_bbox_preds,
            all_layers_denoising_cls_scores,
            all_layers_denoising_bbox_preds,

        ) = self.split_outputs(
            outputs_classes_one2one,
            outputs_coords_one2one,
            dn_meta,
        )
        if self.need_o2m:
            loss_to_o2o_cls_scroes = all_layers_matching_cls_scores[:, :, : - self.num_occlusion_queries, :]
            loss_to_o2o_bbox_preds = all_layers_matching_bbox_preds[:, :, : - self.num_occlusion_queries, :]
        else:
            loss_to_o2o_cls_scroes = all_layers_matching_cls_scores
            loss_to_o2o_bbox_preds = all_layers_matching_bbox_preds

        loss_dict = super(DeformableDETRHead, self).loss_by_feat(
            loss_to_o2o_cls_scroes,
            loss_to_o2o_bbox_preds,
            batch_gt_instances,
            batch_img_metas,
            batch_gt_instances_ignore,
        )
        # NOTE DETRHead.loss_by_feat but not DeformableDETRHead.loss_by_feat
        # is called, because the encoder loss calculations are different
        # between DINO and DeformableDETR.
        if enc_cls_scores is not None:
            # NOTE The enc_loss calculation of the DINO is
            # different from that of Deformable DETR.
            enc_loss_cls, enc_losses_bbox, enc_losses_iou = self.loss_by_feat_single(
                enc_cls_scores,
                enc_bbox_preds,
                batch_gt_instances=batch_gt_instances,
                batch_img_metas=batch_img_metas,
            )
            loss_dict["enc_loss_cls"] = enc_loss_cls
            loss_dict["enc_loss_bbox"] = enc_losses_bbox
            loss_dict["enc_loss_iou"] = enc_losses_iou
        if all_layers_denoising_cls_scores is not None:
            # calculate denoising loss from all decoder layers
            dn_losses_cls, dn_losses_bbox, dn_losses_iou = self.loss_dn(
                all_layers_denoising_cls_scores,
                all_layers_denoising_bbox_preds,
                batch_gt_instances=batch_gt_instances,
                batch_img_metas=batch_img_metas,
                dn_meta=dn_meta,
            )
            # collate denoising loss
            loss_dict["dn_loss_cls"] = dn_losses_cls[-1]
            loss_dict["dn_loss_bbox"] = dn_losses_bbox[-1]
            loss_dict["dn_loss_iou"] = dn_losses_iou[-1]
            for num_dec_layer, (loss_cls_i, loss_bbox_i, loss_iou_i) in enumerate(
                zip(dn_losses_cls[:-1], dn_losses_bbox[:-1], dn_losses_iou[:-1])
            ):
                loss_dict[f"d{num_dec_layer}.dn_loss_cls"] = loss_cls_i
                loss_dict[f"d{num_dec_layer}.dn_loss_bbox"] = loss_bbox_i
                loss_dict[f"d{num_dec_layer}.dn_loss_iou"] = loss_iou_i
        # heatmap loss
        if proposal_cls_logits is not None:

            heatmap_loss_cls = self.loss_heatmap(
                proposal_cls_logits, batch_gt_instances, batch_img_metas
            )
            loss_dict.update(heatmap_loss_cls)

    
        return loss_dict

    def _get_occlusion_gt_bboxes(self, instance, threshold=0.2):
        occs = instance.occs
        return occs >= self.occlusion_threshold

    def loss_heatmap(
        self, proposal_cls_logits, batch_gt_instances: InstanceList, batch_img_metas
    ):

        # 只保留那些和其他gtbox iou大于0.5的gt_bboxes

        # gt_bboxes = [ instance.bboxes[self._get_occlusion_gt_bboxes(instance)] for instance in batch_gt_instances]
        gt_bboxes = [instance.bboxes for instance in batch_gt_instances]
        # gt_labels = [ instance.labels[self._get_occlusion_gt_bboxes(instance)] for instance in batch_gt_instances]
        gt_labels = [instance.labels for instance in batch_gt_instances]

        # self.iou_calculator()

        # torch.Size([2, 80, 144, 192])
        img_shape = batch_img_metas[0]["batch_input_shape"]
        target_result, avg_factor = self.get_heatmap_targets(
            gt_bboxes, gt_labels, proposal_cls_logits.shape, img_shape
        )
        center_heatmap_target = target_result["center_heatmap_target"]
        preds = proposal_cls_logits.sigmoid()
        loss_center_heatmap = self.heatmap_loss(
            preds, center_heatmap_target, avg_factor=avg_factor
        )
        losses = dict()
        losses[f"hp.cls_loss"] = loss_center_heatmap
        return losses

    def get_heatmap_targets(
        self,
        gt_bboxes: List[Tensor],
        gt_labels: List[Tensor],
        feat_shape: tuple,
        img_shape: tuple,
    ):
        img_h, img_w = img_shape[:2]
        bs, _, feat_h, feat_w = feat_shape

        width_ratio = float(feat_w / img_w)
        height_ratio = float(feat_h / img_h)

        center_heatmap_target = gt_bboxes[-1].new_zeros(
            [bs, self.num_classes, feat_h, feat_w]
        )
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
                radius = gaussian_radius([scale_box_h, scale_box_w], min_overlap=0.3)
                radius = max(0, int(radius))
                ind = gt_label[j]
                gen_gaussian_target(
                    center_heatmap_target[batch_id, ind], [ctx_int, cty_int], radius
                )
        avg_factor = max(1, center_heatmap_target.eq(1).sum())
        target_result = dict(
            center_heatmap_target=center_heatmap_target,
        )
        return target_result, avg_factor

    def predict(
        self,
        hidden_states: Tensor,
        references: List[Tensor],
        batch_data_samples: SampleList,
        rescale: bool = True,
        proposal_cls_logits = None
    ) -> InstanceList:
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
            batch_data_samples (list[:obj:`DetDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance`, `gt_panoptic_seg` and `gt_sem_seg`.
            rescale (bool, optional): If `True`, return boxes in original
                image space. Defaults to `True`.

        Returns:
            list[obj:`InstanceData`]: Detection results of each image
            after the post process.
        """
        batch_img_metas = [data_samples.metainfo for data_samples in batch_data_samples]

        outs = self(hidden_states, references)

        predictions = self.predict_by_feat(
            *outs, batch_img_metas=batch_img_metas, rescale=rescale, proposal_cls_logits=proposal_cls_logits
        )
        return predictions

    def predict_by_feat(
        self,
        all_layers_cls_scores: Tensor,
        all_layers_bbox_preds: Tensor,
        batch_img_metas: List[Dict],
        rescale: bool = False,
        proposal_cls_logits = None,
    ) -> InstanceList:
        """Transform a batch of output features extracted from the head into
        bbox results.

        Args:
            all_layers_cls_scores (Tensor): Classification scores of all
                decoder layers, has shape (num_decoder_layers, bs, num_queries,
                cls_out_channels).
            all_layers_bbox_preds (Tensor): Regression outputs of all decoder
                layers. Each is a 4D-tensor with normalized coordinate format
                (cx, cy, w, h) and shape (num_decoder_layers, bs, num_queries,
                4) with the last dimension arranged as (cx, cy, w, h).
            batch_img_metas (list[dict]): Meta information of each image.
            rescale (bool, optional): If `True`, return boxes in original
                image space. Default `False`.

        Returns:
            list[obj:`InstanceData`]: Detection results of each image
            after the post process.
        """
        cls_scores = all_layers_cls_scores[-1]
        bbox_preds = all_layers_bbox_preds[-1]
        # occ_cls_scores = occ_all_layers_cls_scores[-1]
        # occ_bbox_preds = occ_all_layers_bbox_preds[-1]
        # cls_scores = torch.cat([cls_scores, occ_cls_scores], dim=1)
        # bbox_preds = torch.cat([bbox_preds, occ_bbox_preds], dim=1)
        result_list = []
        for img_id in range(len(batch_img_metas)):
            
            img_meta = batch_img_metas[img_id]
            cls_score = cls_scores[img_id]
            bbox_pred = bbox_preds[img_id]
            img_meta = batch_img_metas[img_id]
            results = self._predict_by_feat_single(
                cls_score, bbox_pred, img_meta, rescale
            )
            if proposal_cls_logits is not None and self.show_heatmap:
                H,W = img_meta['ori_shape']
                name = os.path.basename(img_meta['img_path'])
                proposal_cls_logit = F.interpolate(proposal_cls_logits.sigmoid(), size=(H,W), mode='bilinear')
                # 去掉批次维度 [1, H, W] -> [H, W]
                proposal_cls_logit_resized = proposal_cls_logit.squeeze()  # shape: [H, W]
                proposal_cls_logit_resized = (proposal_cls_logit_resized * 255).cpu().numpy().astype(np.uint8)
                plt.figure(figsize=(W / 100, H / 100), dpi=300)  # 设置图形大小为原始图像的比例
                plt.imshow(proposal_cls_logit_resized, cmap='hot', interpolation='bilinear')
                plt.axis('off')  # 不显示坐标轴

                # Step 3: 保存热力图为图片
                plt.savefig(f'heatmap_{name}', bbox_inches='tight', pad_inches=0, dpi=200)
                plt.close()  # 关闭图形
            result_list.append(results)
        return result_list
