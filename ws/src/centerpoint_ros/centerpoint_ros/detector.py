"""Single-sample OpenPCDet inference for CenterPoint, following OpenPCDet's tools/demo.py."""

import logging
import os
from pathlib import Path

import numpy as np
import torch
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import DatasetTemplate
from pcdet.models import build_network, load_data_to_gpu


class CenterPointDetector:
    """Loads a config and checkpoint, and turns Nx5 points into 3D boxes with velocity."""

    def __init__(self, openpcdet_root, config_file, checkpoint):
        if not torch.cuda.is_available():
            # OpenPCDet hard-codes .cuda() in its data-loading and NMS code.
            raise RuntimeError('OpenPCDet needs a GPU; start the container with --gpus all')
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError(f'Checkpoint not found: {checkpoint}')

        # _BASE_CONFIG_ paths in the yaml are relative to OpenPCDet's tools/ directory.
        previous_dir = os.getcwd()
        os.chdir(Path(openpcdet_root) / 'tools')
        try:
            cfg_from_yaml_file(config_file, cfg)
        finally:
            os.chdir(previous_dir)

        features = cfg.DATA_CONFIG.POINT_FEATURE_ENCODING.src_feature_list
        if len(features) != 5:
            raise RuntimeError(f'Expected a 5-feature nuScenes config, got {features}')

        self.class_names = list(cfg.CLASS_NAMES)
        logger = logging.getLogger('pcdet')
        # training=False: no data augmentor, so the nuScenes database files are not needed.
        self._dataset = DatasetTemplate(
            dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, training=False,
            root_path=Path('.'), logger=logger)
        self._model = build_network(
            model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=self._dataset)
        self._load_weights(checkpoint)
        self._model.cuda().eval()

    def _load_weights(self, checkpoint):
        # weights_only stops a downloaded checkpoint running code when it is unpickled,
        # which OpenPCDet's own load_params_from_file does not guard against.
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)['model_state']
        expected, loaded = self._model._load_state_dict(state, strict=False)
        missing = sorted(set(expected) - set(loaded))
        if missing:
            raise RuntimeError(
                f'Checkpoint is missing {len(missing)} weights for this config, '
                f'for example {missing[:3]}')

    @torch.no_grad()
    def detect(self, points):
        """Return (boxes Nx9, scores N, labels N) for an Nx5 float32 array
        (x, y, z, intensity 0-255, time lag s) in the nuScenes-like frame.

        Boxes are (x, y, z, dx, dy, dz, yaw, vx, vy) with z at the box centre, and labels
        are 1-based indices into ``class_names``.
        """
        empty = (np.zeros((0, 9)), np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int64))
        data = self._dataset.prepare_data({'points': points, 'frame_id': 0})
        if len(data['points']) < 10:
            # Nothing to detect in so few points inside the model's range.
            return empty
        batch = self._dataset.collate_batch([data])
        load_data_to_gpu(batch)
        predictions, _ = self._model(batch)
        result = predictions[0]
        return (result['pred_boxes'].cpu().numpy().astype(np.float64),
                result['pred_scores'].cpu().numpy(),
                result['pred_labels'].cpu().numpy())
