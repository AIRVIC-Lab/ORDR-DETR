# dataset settings
dataset_type = 'mmdet.CocoDataset'
data_root = 'data/ShipRSImageNet/'
backend_args = None

train_pipeline = [
    dict(type='mmdet.LoadImageFromFile', backend_args=backend_args),
    dict(
        type='mmdet.LoadAnnotations',
        with_bbox=True,
        with_mask=True,
        poly2mask=False),
    dict(type='ConvertMask2BoxType', box_type='rbox'),
    dict(type='mmdet.Resize', scale=(1024, 1024), keep_ratio=True),
    dict(
        type='mmdet.RandomFlip',
        prob=0.75,
        direction=['horizontal', 'vertical', 'diagonal']),
    dict(
        type='mmdet.Pad', size=(1024, 1024),
        pad_val=dict(img=(114, 114, 114))),
    dict(type='mmdet.PackDetInputs')
]
val_pipeline = [
    dict(type='mmdet.LoadImageFromFile', backend_args=backend_args),
    dict(type='mmdet.Resize', scale=(1024, 1024), keep_ratio=True),
    # avoid bboxes being resized
    dict(
        type='mmdet.LoadAnnotations',
        with_bbox=True,
        with_mask=True,
        poly2mask=False),
    dict(type='ConvertMask2BoxType', box_type='qbox'),
    dict(type='ConvertBoxType', box_type_mapping=dict(gt_bboxes='rbox')),
    dict(
        type='mmdet.Pad', size=(1024, 1024),
        pad_val=dict(img=(114, 114, 114))),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'instances'))
]

metainfo = dict(
    classes=(
        'Other Ship',
        'Other Warship',
        'Submarine',
        'Other Aircraft Carrier',
        'Enterprise',
        'Nimitz',
        'Midway',
        'Ticonderoga',
        'Other Destroyer',
        'Atago DD',
        'Arleigh Burke DD',
        'Hatsuyuki DD',
        'Hyuga DD',
        'Asagiri DD',
        'Other Frigate',
        'Perry FF',
        'Patrol',
        'Other Landing',
        'YuTing LL',
        'YuDeng LL',
        'YuDao LL',
        'YuZhao LL',
        'Austin LL',
        'Osumi LL',
        'Wasp LL',
        'LSD 41 LL',
        'LHA LL',
        'Commander',
        'Other Auxiliary Ship',
        'Medical Ship',
        'Test Ship',
        'Training Ship',
        'AOE',
        'Masyuu AS',
        'Sanantonio AS',
        'EPF',
        'Other Merchant',
        'Container Ship',
        'RoRo',
        'Cargo',
        'Barge',
        'Tugboat',
        'Ferry',
        'Yacht',
        'Sailboat',
        'Fishing Vessel',
        'Oil Tanker',
        'Hovercraft',
        'Motorboat',
        'Dock',
    ))

train_dataloader = dict(
    batch_size=2,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=None,
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        data_root=data_root,
        ann_file='COCO_Format/ShipRSImageNet_bbox_train_level_3.json',
        data_prefix=dict(img='VOC_Format/JPEGImages/'),
        filter_cfg=dict(filter_empty_gt=True),
        pipeline=train_pipeline,
        backend_args=backend_args))
val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        metainfo=metainfo,
        data_root=data_root,
        ann_file='COCO_Format/ShipRSImageNet_bbox_val_level_3.json',
        data_prefix=dict(img='VOC_Format/JPEGImages/'),
        test_mode=True,
        pipeline=val_pipeline,
        backend_args=backend_args))
test_dataloader = val_dataloader

val_evaluator = dict(
    type='DOTAMetric',
    iou_thrs=[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95],
    metric='mAP')
test_evaluator = val_evaluator
