import glob
import os.path as osp
from typing import List

from mmrotate.datasets import DOTADataset
from mmrotate.registry import DATASETS


@DATASETS.register_module(force=True)
class FAIR1MDataset(DOTADataset):
    METAINFO = {
        'classes':
        ('Boeing737', 'Boeing777', 'Boeing747', 'Boeing787', 'A321', 'A220',
         'A330', 'A350', 'C919', 'ARJ21', 'other-airplane', 'Passenger Ship',
         'Motorboat', 'Fishing Boat', 'Tugboat', 'Engineering Ship', 'Liquid Cargo Ship', 'Dry Cargo Ship',
         'Warship', 'other-ship', 'Small Car', 'Bus', 'Cargo Truck', 'Dump Truck', 'Van', 'Trailer', 'Tractor', 'Truck Tractor',
         'Excavator', 'other-vehicle', 'Baseball Field', 'Basketball Court', 'Football Field', 'Tennis Court', 'Roundabout',
         'Intersection', 'Bridge'),
        'class_hierarchy': {
            'root': '__root__',
            'parents': {
                'Airplane': '__root__',
                'Ship': '__root__',
                'Vehicle': '__root__',
                'Court': '__root__',
                'Road': '__root__',
                'Boeing737': 'Airplane',
                'Boeing777': 'Airplane',
                'Boeing747': 'Airplane',
                'Boeing787': 'Airplane',
                'A321': 'Airplane',
                'A220': 'Airplane',
                'A330': 'Airplane',
                'A350': 'Airplane',
                'C919': 'Airplane',
                'ARJ21': 'Airplane',
                'other-airplane': 'Airplane',
                'Passenger Ship': 'Ship',
                'Motorboat': 'Ship',
                'Fishing Boat': 'Ship',
                'Tugboat': 'Ship',
                'Engineering Ship': 'Ship',
                'Liquid Cargo Ship': 'Ship',
                'Dry Cargo Ship': 'Ship',
                'Warship': 'Ship',
                'other-ship': 'Ship',
                'Small Car': 'Vehicle',
                'Bus': 'Vehicle',
                'Cargo Truck': 'Vehicle',
                'Dump Truck': 'Vehicle',
                'Van': 'Vehicle',
                'Trailer': 'Vehicle',
                'Tractor': 'Vehicle',
                'Truck Tractor': 'Vehicle',
                'Excavator': 'Vehicle',
                'other-vehicle': 'Vehicle',
                'Baseball Field': 'Court',
                'Basketball Court': 'Court',
                'Football Field': 'Court',
                'Tennis Court': 'Court',
                'Roundabout': 'Road',
                'Intersection': 'Road',
                'Bridge': 'Road',
            },
            'other_to_parent': {
                'other-airplane': 'Airplane',
                'other-ship': 'Ship',
                'other-vehicle': 'Vehicle',
            },
            'exclude_from_metric': (
                'other-airplane', 'other-ship', 'other-vehicle', )
        },
        # palette is a list of color tuples, which is used for visualization.
        'palette': [(255, 0, 0), (65, 253, 254), (140, 19, 60), (1, 101, 252),
                    (243, 226, 39), (64, 253, 20), (1, 168, 217), (19, 137, 76),
                    (255, 0, 254), (255, 152, 151), (167, 145, 172), (0, 0, 156),
                    (0, 220, 202), (177, 5, 143), (255, 178, 208), (105, 136, 17),
                    (104, 50, 227), (228, 7, 110), (255, 77, 255), (138, 43, 226),
                    (0, 226, 252), (182, 182, 255), (181, 90, 1), (188, 209, 237),
                    (252, 169, 114), (126, 186, 0), (250, 170, 31), (103, 69, 118),
                    (15, 91, 143), (150, 143, 39), (213, 101, 90),
                    (215, 134, 3), (0, 137, 121), (220, 194, 203),
                    (145, 180, 176), (154, 220, 221), (126, 151, 189),
                    (202, 255, 139), (145, 212, 169), (107, 75, 36), (174, 141, 123)]
    }

    def load_data_list(self) -> List[dict]:
        """Load annotations from an annotation file named as ``self.ann_file``
        Returns:
            List[dict]: A list of annotation.
        """  # noqa: E501
        cls_map = {
            c: i
            for i, c in enumerate(self.metainfo['classes'])
        }  # in mmdet v2.0 label is 0-based
        data_list = []
        if self.ann_file == '':
            img_files = glob.glob(
                osp.join(self.data_prefix['img_path'], f'*.{self.img_suffix}'))
            for img_path in img_files:
                data_info = {}
                data_info['img_path'] = img_path
                img_name = osp.split(img_path)[1]
                data_info['file_name'] = img_name
                img_id = img_name[:-4]
                data_info['img_id'] = img_id

                instance = dict(bbox=[], bbox_label=[], ignore_flag=0)
                data_info['instances'] = [instance]
                data_list.append(data_info)

            return data_list
        else:
            txt_files = glob.glob(osp.join(self.ann_file, '*.txt'))
            if len(txt_files) == 0:
                raise ValueError('There is no txt file in '
                                 f'{self.ann_file}')
            for txt_file in txt_files:
                data_info = {}
                img_id = osp.split(txt_file)[1][:-4]
                data_info['img_id'] = img_id
                img_name = img_id + f'.{self.img_suffix}'
                data_info['file_name'] = img_name
                data_info['img_path'] = osp.join(self.data_prefix['img_path'],
                                                 img_name)

                instances = []
                with open(txt_file) as f:
                    s = f.readlines()
                    for si in s:
                        instance = {}
                        bbox_info = si.split()
                        instance['bbox'] = [float(i) for i in bbox_info[:8]]
                        cls_name = ' '.join(bbox_info[8:-1])
                        instance['bbox_label'] = cls_map[cls_name]
                        difficulty = int(bbox_info[-1])
                        if difficulty > self.diff_thr:
                            instance['ignore_flag'] = 1
                        else:
                            instance['ignore_flag'] = 0
                        instances.append(instance)
                data_info['instances'] = instances
                data_list.append(data_info)

            return data_list
