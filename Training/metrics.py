#metrics.py
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
#function to compute the AUROC
def auroc(labels, scores):
    return roc_auc_score(labels, scores)
#function to compute the precision recall AUC
def pr_auc(labels, scores):
    return average_precision_score(labels, scores)
#function to compute the reconstruction error maps
def compute_error_map(inputs, reconstructions):
    return (inputs - reconstructions).abs().mean(dim=1)
