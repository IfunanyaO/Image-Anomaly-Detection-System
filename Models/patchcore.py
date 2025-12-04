# Models/patchcore.py
# import all libraries
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, wide_resnet50_2
from sklearn.neighbors import NearestNeighbors
# ImageNet normalization values 
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1)

class PatchCore:
    def __init__(self, device='cuda', backbone='resnet18', min_size=224,
                 max_memory=10000, coreset_ratio=None):
         #choose CPU if CUDA is unavailable
        if isinstance(device, str) and device.startswith("cuda") and not torch.cuda.is_available():
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
        self.min_size = int(min_size) # use the minimum image resolution for backbone 
        self.max_memory = int(max_memory)#Max number of feature vectors allowed in memory bank
        self.coreset_ratio = coreset_ratio# line of code is the random subsampling ratio

        # Choose backbone
        if backbone == 'wide_resnet50_2':
            try:  # code to try loading large backbone
                fe = wide_resnet50_2(pretrained=True)
            except Exception:
                fe = resnet18(pretrained=True) # code to fallback if model is unavailable
        else:
            fe = resnet18(pretrained=True) # this is the default backbone

        fe.fc = nn.Identity() # code to remove classification head
        self.fe = fe.to(self.device)
        self.fe.eval()  # Setting backbone to inference mode
# the line of code is the memory bank for storing embeddings
        self.memory_embeddings = None
        self.nn_model = None 
        self.fitted = False  # code to track whether fit has been called
 # function to normalize input images
    def _normalize(self, x):
        if x.dtype != torch.float32:# Code to convert to float32
            x = x.float()
        if x.min() < -0.5 and x.max() <= 1.0:  # If values look like [-1,1], convert them to [0,1]
            x = (x + 1.0) / 2.0
        return (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device) # Applying ImageNet normalization so it match backbone's expectations
 # code to prepare batch for backbone
    def _prepare_imgs(self, imgs):
        if imgs.dim() != 4:
            raise ValueError("Expected input tensor [B,C,H,W]")
        if imgs.size(1) == 1: # If image in grayscale, repeat to 3 channels 
            imgs = imgs.repeat(1, 3, 1, 1)
        H, W = imgs.shape[2], imgs.shape[3]#code to resize images if it is too small for ResNet
        if H < self.min_size or W < self.min_size:
            imgs = F.interpolate(imgs, size=(self.min_size, self.min_size),
                                 mode='bilinear', align_corners=False)
        imgs = self._normalize(imgs) # code to apply normalization
        return imgs
 # code to extract features 
    def _extract_numpy(self, imgs):
        imgs = imgs.to(self.device) #code to move images to correct device
        with torch.no_grad():# code to disable gradients for speed
            feats = self.fe(imgs)# code to extract deep features using ResNet
        return feats.cpu().numpy()
 # code to fit memory bank
    def fit(self, dataloader_or_dataset):
        feats = [] # List to store the feature extracted batches
        for batch in dataloader_or_dataset: # For loop to loop over dataset or dataloader
            if isinstance(batch, (list, tuple)): # code to support datasets that return img or label or both
                imgs = batch[0]
            else:
                imgs = batch
            if not isinstance(imgs, torch.Tensor): # Skip invalid items
                continue
            imgs = self._prepare_imgs(imgs)# code to normalize and prepare images
            f = self._extract_numpy(imgs)  #line of code to extract deep features
            feats.append(f) #code to save batch of features
        if len(feats) == 0:# line of code is use to ensure we extracted at least one feature batch
            raise ValueError("PatchCore.fit: no images found")
        mem = np.concatenate(feats, axis=0)

        # Apply coreset sampling if requested
        if self.coreset_ratio is not None:
            k = int(mem.shape[0] * float(self.coreset_ratio)) # Number of samples to keep
            k = max(k, 1) # code to make sure we always keep at least 1
            idx = np.random.choice(mem.shape[0], k, replace=False)
            mem = mem[idx]
        elif mem.shape[0] > self.max_memory: # Otherwise limit memory size if too large
            idx = np.random.choice(mem.shape[0], self.max_memory, replace=False)
            mem = mem[idx]
  # line of code to store memory embeddings
        self.memory_embeddings = mem
        self.nn_model = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(self.memory_embeddings)
        self.fitted = True
        print(f"[PatchCore] memory bank size: {self.memory_embeddings.shape[0]} | feat dim: {self.memory_embeddings.shape[1]}") # Logging for debugging
 # Function use to extract feature from API
    def extract_features(self, x):
        imgs = self._prepare_imgs(x)
        feats = self._extract_numpy(imgs)
        return feats
# function use to compute anomaly score
    def score(self, x, coreset_ratio=None):
        if not self.fitted or self.nn_model is None:
            raise RuntimeError("PatchCore.score called before fit()")
        feats = self.extract_features(x) # code to extract features for input
        distances, _ = self.nn_model.kneighbors(feats)
        return distances.flatten()  # Flatten shape 
