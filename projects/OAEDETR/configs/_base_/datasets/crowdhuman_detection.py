import sys
import os
# dataset settings
dataset_type = 'CrowdHumanDataset'
data_root = '/home/syang/workspaces/datasets/CrowdHuman'

backend_args = None
max_width = 1333
train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='RandomChoiceResize',
        scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                            (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                            (736, 1333), (768, 1333), (800, 1333)],
                    keep_ratio=True)
       ,
    dict(type='PackDetInputs')
]
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='Resize', scale=(max_width, 800), keep_ratio=True),
    # If you don't have a gt annotation, delete the pipeline
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor'))
]
if 'MMDET_DEBUG' in os.environ :
    train_ann_file = 'annotations/new_annotation_train_debug.odgt'
    val_ann_file = 'annotations/new_annotation_val_debug.odgt'
    eval_ann_file = data_root + '/annotations/new_annotation_val_debug.odgt'
else:
    train_ann_file = 'annotations/new_annotation_train.odgt'
    val_ann_file = 'annotations/annotation_val.odgt'
    eval_ann_file = data_root + '/annotations/annotation_val.odgt'



train_dataloader = dict(
    batch_size=3,
    num_workers=1,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=None,  # The 'batch_sampler' may decrease the precision
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=train_ann_file,
        data_prefix=dict(img='Images/'),
        extra_ann_file = data_root + '/annotations/id_hw_train.json',
        filter_cfg=dict(filter_empty_gt=True, min_size=32),
        pipeline=train_pipeline,
        _scope_ = 'mmdet',
        backend_args=backend_args))
val_dataloader = dict(
    batch_size=4,
    num_workers=1,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=val_ann_file,
        extra_ann_file = data_root + '/annotations/id_hw_val.json',
        data_prefix=dict(img='Images/'),
        test_mode=True,
        pipeline=test_pipeline,
        _scope_ = 'mmdet',
        backend_args=backend_args))
test_dataloader = val_dataloader

val_evaluator = dict(
    type='CrowdHumanMetric',
    ann_file=eval_ann_file,
    metric=['AP', 'MR'],
    _scope_ = 'mmdet',
    backend_args=backend_args)
test_evaluator = val_evaluator
