# utils.py (full updated)
import os
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay

# code to set seed for reproducibility
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)  # Set seed for NumPy to random numbers
    torch.manual_seed(seed)
    if torch.cuda.is_available(): # If GPU exists
        torch.cuda.manual_seed_all(seed) # then set seed for all GPU devices
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False  # Disable optimization 


def get_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # Choose GPU or CPU
    print(f"Using device: {device}")
    return device

# code to ensure directory exists
def ensure_dir(path):
    """Ensure that a directory exists."""
    if path is None or path == "": # Ignore any empty paths
        return
    if not os.path.exists(path):  # If directory does not exist
        os.makedirs(path)#then create directory
        print(f"Created directory: {path}")


def visualize_reconstruction(original, reconstructed, n=5):
    #Visualize original vs reconstructed samples side-by-side.
    original = original.detach().cpu().numpy() # Code to convert original tensor
    reconstructed = reconstructed.detach().cpu().numpy()# Code to convert reconstructed tensor
    fig, axes = plt.subplots(2, n, figsize=(12, 4))
    for i in range(n): # code to loop over samples
        axes[0, i].imshow(original[i].transpose(1, 2, 0).squeeze(), cmap='gray')
        axes[0, i].set_title("Original")
        axes[0, i].axis('off')# Remove axis

        axes[1, i].imshow(reconstructed[i].transpose(1, 2, 0).squeeze(), cmap='gray')
        axes[1, i].set_title("Reconstructed")
        axes[1, i].axis('off')# Remove axis
    plt.tight_layout()  # code to adjust spacing
    plt.show()


def plot_loss_curve(loss_history, save_path=None):
    # Plot training loss curve.
    plt.figure(figsize=(6, 4)) # Code to create figure
    plt.plot(loss_history, label='Training Loss', linewidth=2)
    plt.title("Training Loss Curve")
    plt.xlabel("Epoch") # X axis label
    plt.ylabel("Loss") # Y axis label
    plt.legend()# code to show legend
    plt.grid(True)
    if save_path:
        plt.savefig(save_path)# code to save plot
        print(f"Loss curve saved at {save_path}")
    plt.show()# code to show figure

#Code to compute ROC curve and AUC.
def compute_roc_auc(y_true, scores):
    fpr, tpr, _ = roc_curve(y_true, scores) # Code to compute ROC points
    auc_score = auc(fpr, tpr) # Code to compute AUC
    return fpr, tpr, auc_score

#code to plot confusion matrix.
def plot_confusion(y_true, y_pred, labels=[0, 1]):# compute confusion matrix.
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Normal', 'Anomaly'])
    disp.plot(cmap='Purples') # Plot with purple color
    plt.title("Confusion Matrix")# title
    plt.show() # Display plot


def save_checkpoint(model, optimizer, epoch, loss, path):
    """Save model and optimizer state."""
    ensure_dir(os.path.dirname(path))# code to ensure directory exists
    torch.save({# code to save checkpoint
        'epoch': epoch,
        'model_state_dict': model.state_dict(),# code to save model weights
        'optimizer_state_dict': optimizer.state_dict() if optimizer is not None else None,
        'loss': loss, #Code to save last loss
    }, path)
    print(f"Checkpoint saved to {path}")# print statement to confirm save

#load checkpoint for utility
def load_checkpoint(model, optimizer, path, device):
    """Load a saved model checkpoint."""
    if not os.path.exists(path):  # If checkpoint missing
        raise FileNotFoundError(f"Checkpoint not found at {path}")
    checkpoint = torch.load(path, map_location=device)  # Load checkpoint on correct device
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None and 'optimizer_state_dict' in checkpoint and checkpoint['optimizer_state_dict'] is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint.get('epoch', None)
    loss = checkpoint.get('loss', None)
    print(f"Loaded checkpoint from {path} (Epoch {epoch}, Loss {loss})")
    return model, optimizer, epoch, loss

#code to normalize tensor
def normalize_tensor(tensor, eps=1e-8):
    t_min = tensor.min() # Minimum value
    t_max = tensor.max()  # Maximum value
    return (tensor - t_min) / (t_max - t_min + eps)

# early stopping class to stop training when validation loss doesn't improve
class EarlyStopping:
    def __init__(self, patience=5, verbose=False, delta=0.0, path='checkpoint.pt'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0  # code for the number of bad epochs
        self.best_loss = None # code for the Best recorded loss
        self.early_stop = False  # code to know if training should stop
        self.delta = delta
        self.path = path # Path to save best model

    def __call__(self, val_loss, model):
        if self.best_loss is None: # code to initialize the best loss
            self.best_loss = val_loss
            self.save_checkpoint(val_loss, model)
        elif val_loss > self.best_loss - self.delta:  # If there is no improvement
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter} of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:# when improvement is found
            self.best_loss = val_loss
            self.save_checkpoint(val_loss, model)
            self.counter = 0  # code to reset counter

    def save_checkpoint(self, val_loss, model):
        torch.save(model.state_dict(), self.path)#code to save model weights
        if self.verbose:
            print(f"Validation loss decreased — model saved at {self.path}")
