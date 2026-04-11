_base_ = [
    './_base_/datasets/crowdhuman_detection.py', './_base_/default_runtime.py'
]
custom_imports = dict(imports=['projects.OAEDETR.models'])
num_occlusion_queries = 0
num_total_queries = 1000
with_cdn = True #True for DINO
with_enc_feature_fuser = True  #multi-scale feature fuser for heatmap
with_query_enhance = False      # OKM enhance
with_occlusion_relation = False  # occlusion relation mask generator for self attention
with_heatmap = True
model = dict(
    type='OAE_DETR',
    num_queries=num_total_queries,  # num_matching_queries
    # num_occlusion_queries = num_occlusion_queries,
    num_occlusion_queries = num_occlusion_queries,
    with_box_refine=True,
    as_two_stage=True,
    with_query_enhance = with_query_enhance,
    with_enc_feature_fuser=with_enc_feature_fuser,
    with_cdn = with_cdn, # 是否启用DN模块
    with_heatmap = with_heatmap,
    query_proposal_cfg = dict(
                    type = 'QueryProposalV2',
                    num_queries=num_occlusion_queries),
    feature_fuser_cfg = dict(
                    type = 'LowLevelFeatureFuserV2',
                    in_channels=[256, 256, 256],
                    num_layers = 3, # num_layers 4 donates fusing feature maps on all layers
                ),
    data_preprocessor=dict(
        type='DetDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_size_divisor=1),
    backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN', requires_grad=False),
        norm_eval=True,
        style='pytorch',
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
    neck=dict(
        type='ChannelMapper',
        in_channels=[512, 1024, 2048],
        kernel_size=1,
        out_channels=256,
        act_cfg=None,
        norm_cfg=dict(type='GN', num_groups=32),
        num_outs=4),
    encoder=dict(
        num_layers=6,
        layer_cfg=dict(
            self_attn_cfg=dict(embed_dims=256, num_levels=4,
                               dropout=0.0),  # 0.1 for DeformDETR
            ffn_cfg=dict(
                embed_dims=256,
                feedforward_channels=2048,  # 1024 for DeformDETR
                ffn_drop=0.0))),  # 0.1 for DeformDETR
    decoder=dict(
        num_layers=6,
        num_occlusion_query = num_occlusion_queries,
        with_occlusion_relation = with_occlusion_relation,
        return_intermediate=True,
        layer_cfg=dict(
            self_attn_cfg=dict(embed_dims=256, num_heads=8,
                               dropout=0.0),  # 0.1 for DeformDETR
            cross_attn_cfg=dict(embed_dims=256, num_levels=4,
                                dropout=0.0),  # 0.1 for DeformDETR
            ffn_cfg=dict(
                embed_dims=256,
                feedforward_channels=2048,  # 1024 for DeformDETR
                ffn_drop=0.0)),  # 0.1 for DeformDETR
        post_norm_cfg=None),
    positional_encoding=dict(
        num_feats=128,
        normalize=True,
        offset=0.0,  # -0.5 for DeformDETR
        temperature=20),  # 10000 for DeformDETR
    bbox_head=dict(
        type='OAEHead',
        num_classes=1,
        sync_cls_avg_factor=True,
        num_occlusion_queries=num_occlusion_queries,
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0),  # 2.0 in DeformDETR
        loss_bbox=dict(type='L1Loss', loss_weight=5.0),
        loss_iou=dict(type='GIoULoss', loss_weight=2.0),
        loss_heatmap = dict(
                    type='GaussianFocalLoss',
                    pos_weight=0.25,
                    neg_weight=0.75,
                    loss_weight=1.0)),
        
    dn_cfg=dict(  # TODO: Move to model.train_cfg ?
        # num_occlusion_queries = num_occlusion_queries,
        label_noise_scale=0.5,
        box_noise_scale=1.0,  # 0.4 for DN-DETR
        group_cfg=dict(dynamic=True, num_groups=None,
                       num_dn_queries=100)),  # TODO: half num_dn_queries
    # training and testing settings
    train_cfg=dict(
        assigner=dict(
            type='HungarianAssigner',
            match_costs=[
                dict(type='FocalLossCost', weight=2.0),
                dict(type='BBoxL1Cost', weight=5.0, box_format='xywh'),
                dict(type='IoUCost', iou_mode='giou', weight=2.0)
            ])),
    test_cfg=dict(max_per_img=300))

# train_pipeline, NOTE the img_scale and the Pad's size_divisor is different
# from the default setting in mmdet.
num_gpu = 1
train_batch_size = 3

train_dataloader = dict( batch_size=train_batch_size, )
val_dataloader = dict(batch_size=16, )
max_epochs=50
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')
param_scheduler = [
    dict(
        type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=400),
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[40,],
        gamma=0.1)
] 

# optimizer
auto_scale_lr = dict(base_batch_size=num_gpu * train_batch_size)
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.0001, weight_decay=0.0001),
    clip_grad=dict(max_norm=0.1, norm_type=2),)

