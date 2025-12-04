# Models/padim.py
#import all libraries
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18
# ImageNet normalization values 
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1)

class PaDiM:
    def __init__(self, device='cuda', backbone='resnet18', min_size=224, cov_reg=1e-2, max_memory=10000):
        # choose cpu device if cuda available
        if isinstance(device, str) and device.startswith("cuda") and not torch.cuda.is_available():
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
        self.min_size = int(min_size)# use the minimum image resolution for backbone 
        self.cov_reg = float(cov_reg)# regularization added to the matrix
        self.max_memory = int(max_memory)#Max number of feature vectors allowed in memory bank

        # backbone selection but only resnet18 supported
        if backbone in ("resnet18", "wide_resnet50_2") and backbone.startswith("resnet"):
            self.feature_extractor = resnet18(pretrained=True)
            self.feature_extractor.fc = nn.Identity()# code to remove classification head
        else:
            # fallback to resnet18 if backbone is not supported
            self.feature_extractor = resnet18(pretrained=True)
            self.feature_extractor.fc = nn.Identity()
  # code to move backbone to the correct device
        self.feature_extractor.to(self.device)
        self.feature_extractor.eval()# code to set to inference mode
#statistic placeholders
        self.mean = None
        self.cov = None
        self.inv_cov = None
        self.fitted = False #code to track if fit was executed
 # function to normalize input images
    def _normalize_tensor(self, x):
        if x.dtype != torch.float32:# Code to convert to float32
            x = x.float()
        if x.min() < -0.5 and x.max() <= 1.0: # If values look like [-1,1], convert them to [0,1]
            x = (x + 1.0) / 2.0
        # code to get normalization constants on the correct device
        mean = IMAGENET_MEAN.to(x.device)
        std  = IMAGENET_STD.to(x.device)
        return (x - mean) / std # Applying ImageNet normalization
 # code to prepare image for backbone
    def _prepare_imgs(self, imgs: torch.Tensor):
        if imgs.dim() != 4:
            raise ValueError("Expected 4D tensor [B,C,H,W]")# Must be a 4D tensor [B, C, H, W]
        if imgs.size(1) == 1:# If image in grayscale, repeat to 3 channels 
            imgs = imgs.repeat(1, 3, 1, 1)
        H, W = imgs.shape[2], imgs.shape[3]#code to resize images if it is too small for ResNet
        if H < self.min_size or W < self.min_size:
            imgs = F.interpolate(imgs, size=(self.min_size, self.min_size), mode='bilinear', align_corners=False)
        imgs = self._normalize_tensor(imgs) # line of code is used to normalize using ImageNet statistics
        return imgs
# code to extract features 
    def _extract_numpy_feats(self, imgs: torch.Tensor):
        imgs = imgs.to(self.device)#code to move images to correct device
        with torch.no_grad():# code to disable gradients during inference
            feats = self.feature_extractor(imgs)# code to extract deep features using ResNet
        return feats.cpu().numpy()  # Move to CPU + convert to numpy
 # Function to fit PaDiM model on training images
    def fit(self, dataloader_or_dataset):
        feat_list = []# List to store the feature extracted batches
        n_seen = 0#
        for batch in dataloader_or_dataset:  # for loop to loop over dataloader or dataset
            if isinstance(batch, (list, tuple)):# code to extract only images
                imgs = batch[0]
            else:
                imgs = batch
            if not isinstance(imgs, torch.Tensor):# Skip invalid items
                continue
            imgs = self._prepare_imgs(imgs)# code to normalize and prepare images
            feats = self._extract_numpy_feats(imgs)# code to extract deep features
            feat_list.append(feats)# code to save features
            n_seen += feats.shape[0]
            if n_seen >= self.max_memory:#if memory limit exceeded then stop
                break
        if len(feat_list) == 0:# code tonsure at least one batch was processed
            raise ValueError("PaDiM.fit: no images collected")
        all_feats = np.concatenate(feat_list, axis=0)
        if all_feats.shape[0] > self.max_memory:
            idx = np.random.choice(all_feats.shape[0], self.max_memory, replace=False)
            all_feats = all_feats[idx]
        self.mean = np.mean(all_feats, axis=0)
        cov = np.cov(all_feats, rowvar=False)# Code to compute covariance matrix
        diag = np.eye(cov.shape[0]) * self.cov_reg
        self.cov = cov + diag
        try:# Code to compute inverse covariance
            self.inv_cov = np.linalg.pinv(self.cov)
        except Exception:
            self.inv_cov = np.linalg.pinv(cov + np.eye(cov.shape[0]) * (self.cov_reg * 10.0))
        self.fitted = True
        print(f"[PaDiM] fitted on {all_feats.shape[0]} samples; feat dim={self.mean.shape[0]}")
#code to compute anomaly score
    def score(self, x):
        if not self.fitted:
            raise RuntimeError("PaDiM.score called before fit()")
        if not isinstance(x, torch.Tensor):
            raise ValueError("PaDiM.score expects a torch.Tensor input.")
        imgs = self._prepare_imgs(x)# code to  prepare images
        feats = self._extract_numpy_feats(imgs)# code to extract features
        diff = feats - self.mean[None, :]# Compute difference from mean
        scores = np.einsum('ij,jk,ik->i', diff, self.inv_cov, diff)
        return scores
# function to produce heatmap scores
    def score_heatmap(self, x):
        imgs = x
        B, C, H, W = imgs.shape # code to get batch dimensions
        scores = self.score(imgs)
        heatmaps = torch.tensor(scores).view(B,1,1,1).repeat(1,1,H,W)
        return heatmaps
#function to save heatmaps to file
    def save_heatmap(self, heatmap, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True) # Ensure output directory exists
        import matplotlib.pyplot as plt
        h = heatmap.squeeze().cpu().numpy() if isinstance(heatmap, torch.Tensor) else np.array(heatmap) # Code to convert to numpy for plotting
        plt.imshow(h, cmap='hot')# plot heatmap
        plt.axis('off')
        plt.savefig(path, bbox_inches='tight', pad_inches=0)#save image with no borders
        plt.close()
