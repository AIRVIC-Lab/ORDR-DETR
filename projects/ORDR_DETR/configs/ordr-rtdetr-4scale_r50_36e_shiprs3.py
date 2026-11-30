_base_ = ['../../RotatedRTDETR/configs/rotated-rtdetr-4scale_r50_36e_shiprs3.py']

custom_imports = dict(
    imports=['projects.ORDR_DETR.ordr_detr'], allow_failed_imports=False)

model = dict(
    type='ORDRRTDETR',
    backbone=dict(out_indices=(0, 1, 2, 3)),
    detail_encoder=dict(
        in_channels=256,
        out_channels=128,
        kernel_size=1,
        norm_cfg=dict(type='GN', num_groups=32),
        act_cfg=None),
    decoder=dict(
        dqr_cfg=dict(
            dqr_layers=[4, 5],
            bbox_roi_extractor=dict(
                type='RotatedSingleRoIExtractor',
                roi_layer=dict(
                    type='RoIAlignRotated',
                    output_size=5,
                    sampling_ratio=2,
                    clockwise=True),
                out_channels=128,
                featmap_strides=[4]),
            detail_dims=128,
            embed_dims=256,
            num_strip_bins=5,
            gate_bias=-2.0,
            dropout=0.0)),
    bbox_head=dict(
        _delete_=True,
        type='OGQRRTDETRHead',
        num_classes=50,
        sync_cls_avg_factor=True,
        loss_rank=dict(
            type='RTDETRVarifocalLoss',
            use_sigmoid=True,
            alpha=0.75,
            gamma=2.0,
            iou_weighted=True,
            loss_weight=1.0),
        loss_bbox=dict(
            type='AngleWeightedL1Loss', angle_weight=0.2, loss_weight=5.0),
        loss_iou=dict(type='RotatedIoULoss', mode='linear', loss_weight=2.0),
        loss_cls=dict(
            type='mmdet.FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=2.0)),
    train_cfg=dict(
        cls_assigner=dict(
            type='mmdet.MaxIoUAssigner',
            pos_iou_thr=0.5,
            neg_iou_thr=0.5,
            min_pos_iou=0.5,
            match_low_quality=False,
            iou_calculator=dict(type='RBboxOverlaps2D'),
            ignore_iof_thr=-1)))
