# Models/demo_model.py
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
#function to compute AUROC 
def auroc(labels, scores):
    return roc_auc_score(labels, scores)
#function to compute precision recall AUC
def pr_auc(labels, scores):
    return average_precision_score(labels, scores)
#function to compute the reconstruction error maps
def compute_error_map(inputs, reconstructions):
    import torch # importing torch
    if inputs.dim() == 3:# If inputs tensor has 3 dimensions then add a new leading dimension
        inputs = inputs.unsqueeze(0)
    if reconstructions.dim() == 3:# If reconstruction tensor has 3 dimensions then add a new leading dimension
        reconstructions = reconstructions.unsqueeze(0)
    return (inputs - reconstructions).abs().mean(dim=1)  # [B,H,W]
