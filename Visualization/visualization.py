# Visualization/visualization.py
# Import all libraries
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import torchvision.utils as vutils
import torch
# Plot the ROC curve with the given labels and anomaly scores
def plot_roc(labels, scores, save_path=None, show=False):
    labels = np.asarray(labels).astype(int) # Code to convert inputs to numpy arrays
    scores = np.asarray(scores).astype(float)
    if labels.size == 0 or scores.size == 0: # If statement to check for empty input arrays
        raise ValueError("Empty labels or scores passed to plot_roc()")
    uniques = np.unique(labels)# Ensure labels are labelled correctly and contain exactly 0 or 1
    if uniques.shape[0] != 2 or not set(uniques.tolist()).issubset({0,1}):
        raise ValueError("plot_roc requires binary labels (0 and 1). Received labels: " + str(uniques.tolist()))
 # Code to compute ROC curve
    try:
        fpr, tpr, _ = roc_curve(labels, scores)# line of code for false positive and true positive rates
        roc_auc = auc(fpr, tpr) # code to calculate AUC
    except Exception as e:
        raise RuntimeError(f"Failed to compute ROC curve: {e}")
# Code to create a new figure for ROC curve
    plt.figure(figsize=(6,6))
    plt.plot(fpr, tpr, lw=2, label=f'AUC = {roc_auc:.4f}') # code to plot ROC curve line
    plt.plot([0,1], [0,1], linestyle='--', color='gray', linewidth=1)
    plt.xlim([0.0,1.0])
    plt.ylim([0.0,1.05])
    plt.xlabel('False Positive Rate')# X axis label
    plt.ylabel('True Positive Rate')# Y axis label
    plt.title('ROC Curve')#title
    plt.legend(loc='lower right')# code to show legend
    plt.grid(True) # code to show grid

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
    if show:
        plt.show()
    plt.close()
    return roc_auc # return roc auc

def save_image_grid(tensor_images, path, nrow=8):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if isinstance(tensor_images, (list, tuple)):
        # code to try to stack tensors
        tensor_images = torch.stack([t if isinstance(t, torch.Tensor) else torch.from_numpy(np.array(t)).permute(2,0,1) for t in tensor_images])
    if isinstance(tensor_images, torch.Tensor):
        grid = vutils.make_grid(tensor_images, nrow=nrow, normalize=True, pad_value=1)
        ndarr = grid.mul(255).byte().permute(1,2,0).cpu().numpy()
        plt.imsave(path, ndarr)
    else:
        # code to fallback and  try numpy array
        arr = np.asarray(tensor_images)
        plt.imsave(path, arr)
