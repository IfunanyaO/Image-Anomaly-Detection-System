# Training/anomaly_scoring.py
# import all libraries
import torch
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

def compute_reconstruction_error(inputs: torch.Tensor, reconstructions: torch.Tensor):
    if not isinstance(inputs, torch.Tensor):# Code to convert input to tensor
        inputs = torch.as_tensor(inputs)
    if not isinstance(reconstructions, torch.Tensor):# Code to reconstruction to tensor
        reconstructions = torch.as_tensor(reconstructions)

    # code to ensure both input and reconstruction are 4D tensors [B,C,H,W]
    if inputs.dim() == 3:
        inputs = inputs.unsqueeze(0)
    if reconstructions.dim() == 3:
        reconstructions = reconstructions.unsqueeze(0)

     # If reconstruction spatial size doesn't match input then resize it
    if reconstructions.shape[2:] != inputs.shape[2:]:
        try:
            reconstructions = torch.nn.functional.interpolate(reconstructions, size=inputs.shape[2:], mode="bilinear", align_corners=False)
        except Exception:
            pass

    # code to align channels count if mismatch
    if reconstructions.shape[1] != inputs.shape[1]:
        if reconstructions.shape[1] == 1 and inputs.shape[1] == 3:
            reconstructions = reconstructions.repeat(1, 3, 1, 1)
        elif reconstructions.shape[1] == 3 and inputs.shape[1] == 1:
            reconstructions = reconstructions.mean(dim=1, keepdim=True)

    # Compute MSE per sample
    try:
        errors = ((inputs - reconstructions) ** 2).mean(dim=list(range(1, inputs.dim())))
        errors = errors.detach().cpu().numpy() # code to move error values to CPU and convert to NumPy
        # replace NaNs or Infs with large finite numbers
        errors = np.nan_to_num(errors, nan=1e6, posinf=1e6, neginf=0.0)
        return errors
    except Exception:
        # fallback scalar large errors so that anomalies are high
        return np.full((inputs.shape[0],), 1e6, dtype=np.float32)


def compute_scores(model, inputs: torch.Tensor, model_type: str = "cae", device: str = "cpu"):
    model.eval()# code to put model into evaluation mode
    inputs_orig = inputs# code to move error values to CPU and convert to NumPy
    inputs = inputs.to(device)# code to move inputs to GPU or CPU device
    with torch.no_grad():
        if model_type.lower() in ["cae", "vae", "perceptual", "hybrid", "ganomaly", "padim", "patchcore"]:
            out = model(inputs)# forward pass
            recon = out[0] if isinstance(out, (tuple, list)) else out
            if recon is None:
                # code to fallback to extremely high error so anomalies score is high
                return np.full((inputs.size(0),), 1e6, dtype=np.float32)
            # code to move both to CPU for the error function to avoid device mismatch
            return compute_reconstruction_error(inputs_orig.cpu(), recon.cpu())
        else:
            if hasattr(model, "score"):# if model then implement score
                scores = model.score(inputs)
                return np.array(scores)
            elif hasattr(model, "compute_scores"):#code to fall back method name
                scores = model.compute_scores(inputs)
                return np.array(scores)
            else:# if neither function exist then raise error
                raise AttributeError("Model does not implement 'score' or 'compute_scores'")
#function to compute AUROC 
def compute_auroc(labels, scores):
    try:
        return roc_auc_score(labels, scores)
    except Exception:
        return float('nan')
#function to compute precision recall AUC
def compute_prauc(labels, scores):
    try:
        return average_precision_score(labels, scores)
    except Exception:
        return float('nan')
