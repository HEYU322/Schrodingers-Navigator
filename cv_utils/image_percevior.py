from contextlib import nullcontext

import torch
import numpy as np

from .glee_detector import (GLEE_CONFIG_PATH, GLEE_CHECKPOINT_PATH,
                            initialize_glee, glee_segmentation, visualize_segmentation)
class GLEE_Percevior:
    def __init__(self,
                 glee_config=GLEE_CONFIG_PATH,
                 glee_checkpoint=GLEE_CHECKPOINT_PATH,
                 device = "cuda:0", visualize=True):
        self.device = device
        self.visualize = visualize
        with torch.cuda.device(device) if torch.device(device).type == "cuda" else nullcontext():
            self.glee_model = initialize_glee(glee_config,glee_checkpoint,device)
    def perceive(self,image,confidence_threshold=0.25,area_threshold=2500):
        # GLEE's deformable-attention CUDA extension uses the current stream without
        # a device guard. Bind it per call: FW may have changed the caller's device,
        # and a new service request thread starts with its own current device.
        with torch.cuda.device(self.device) if torch.device(self.device).type == "cuda" else nullcontext():
            pred_bboxes, pred_masks, pred_class, pred_confidence = glee_segmentation(image,self.glee_model,threshold_select=confidence_threshold,device=self.device)
        if len(pred_class) == 0:
            return [],[],[],[image]
        mask_area = np.array([mask.sum() for mask in pred_masks])
        bbox_trust = np.array([(bbox[0] > 20) & (bbox[2] < image.shape[1] - 20) for bbox in pred_bboxes])
        visualization = image
        if self.visualize:
            visualization = visualize_segmentation(image,pred_class[(mask_area>area_threshold) & bbox_trust],pred_masks[(mask_area>area_threshold) & bbox_trust])
        return pred_class[(mask_area>area_threshold) & bbox_trust],pred_masks[(mask_area>area_threshold) & bbox_trust],pred_confidence[(mask_area>area_threshold) & bbox_trust],[visualization]
