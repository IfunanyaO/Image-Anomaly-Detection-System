# Training/evaluator.py
#import all libraries
import os
import torch
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np
from sklearn.metrics import roc_auc_score
from torchvision import transforms
import torch.nn as nn

from Visualization.visualization import plot_roc, save_image_grid

class Evaluator:

    def __init__(self, model, dataloader, device="cpu", model_type="cae",
                 output_dir="outputs", max_gradcam=200, coreset_ratio=None, normal_label=None):
        self.model = model
        self.dataloader = dataloader
        self.model_type = model_type.lower()  # type of model
        self.output_dir = output_dir
        self.max_gradcam = int(max_gradcam)
        self.coreset_ratio = coreset_ratio
        self.normal_label = normal_label

        # use cpu device if cuda is unavailable
        if isinstance(device, str):
            if device.startswith("cuda") and not torch.cuda.is_available():
                self.device = torch.device("cpu")
            else:
                self.device = torch.device(device)
        else:
            self.device = torch.device(device)

        # move model if nn.Module
        if isinstance(self.model, nn.Module):  # If model is a PyTorch module, move to device and set to eval mode
            self.model.to(self.device)
            self.model.eval()
        else:
            print(f" Model {type(self.model)} is not a PyTorch nn.Module; skipping .to(device)/.eval()")

        # storage for computed anomaly scores and labels
        self.scores = []
        self.labels = []
        self.raw_labels = []   # code to keep original labels 

    # function of small helpers us to align input and reconstruction
    def _align_tensors(self, inp, recon):
        if recon is None:
            return None

        if not isinstance(recon, torch.Tensor):
            recon = torch.as_tensor(recon, device=inp.device)

        # If recon batch size is 1 but input batch larger then repeat if recon batch is 1
        if recon.shape[0] != inp.shape[0] and recon.shape[0] == 1:
            recon = recon.repeat(inp.shape[0], *([1] * (recon.dim()-1)))

        recon = recon.to(inp.device)

        # If spatial dims mismatch then resize spatial dims as needed
        if recon.dim() >= 4 and recon.shape[2:] != inp.shape[2:]:
            recon = F.interpolate(recon, size=inp.shape[2:], mode="bilinear", align_corners=False)

        # channel alignment if number of channels mismatch
        if recon.dim() >= 4 and recon.shape[1] != inp.shape[1]:
            if recon.shape[1] == 1 and inp.shape[1] == 3:
                recon = recon.repeat(1,3,1,1)
            elif recon.shape[1] == 3 and inp.shape[1] == 1:
                recon = recon.mean(dim=1, keepdim=True)
# Return recon only if the shape now matches input exactly else return None
        return recon if recon.shape == inp.shape else None
# function to convert a list of scores to numpy array and replace NaNs
    def _safe_scores_array(self, scores):
        arr = np.array(scores, dtype=float)
        return np.nan_to_num(arr, nan=0.0, posinf=np.finfo(np.float32).max,
                             neginf=np.finfo(np.float32).min)

    # main metrics
    def compute_metrics(self, debug_print=False):
        self.scores = []
        self.labels = []
        self.raw_labels = []

        # Code to collect all batches first from dataloader
        batches = []
        for batch in self.dataloader:
            batches.append(batch)

        # code to collect raw labels to detect label distribution or multiclass
        all_raw = []
        for batch in batches:
            if isinstance(batch, (list, tuple)):
                _, batch_y = batch[0], batch[1]
            else:
                batch_y = torch.zeros(len(batch), dtype=torch.int64)
            if isinstance(batch_y, torch.Tensor):
                all_raw.extend(batch_y.detach().cpu().numpy().tolist())
            else:
                all_raw.extend(list(batch_y))

        # code to determine which label is or handle multiclass if not binary
        if self.normal_label is not None:
            label_mode = self.normal_label
        elif len(all_raw) == 0:
            label_mode = 0
        else:
            unique, counts = np.unique(all_raw, return_counts=True)
            if set(unique).issubset({0,1}) and len(unique) <= 2:
                label_mode = None  # do nothing because it is already binary 0 or 1
            else:
                # choose majority as "normal" for binary wrapping behavior 
                idx = np.argmax(counts)
                label_mode = unique[idx]
                if debug_print:
                    print(f"Detected multiclass labels -> will treat {label_mode} as normal for binary mapping when required")

        # scoring loop to loop over batches to compute scores
        for batch in tqdm(batches, desc="Computing scores"):
            if isinstance(batch, (list, tuple)):
                x, y = batch[0], batch[1]
            else:
                x = batch
                y = torch.zeros(len(x), dtype=torch.int64)

            # ensure x tensor if x not tensor then convert it
            if not isinstance(x, torch.Tensor):
                try:
                    x = torch.stack([transforms.ToTensor()(img) for img in x])
                except Exception:
                    # if images are already tensors in list form, convert
                    x = torch.as_tensor(x)

            x = x.to(self.device)
            # code to label to python ints
            batch_labels = [int(v) for v in (y.detach().cpu().numpy().tolist() if isinstance(y, torch.Tensor) else list(y))]
            self.raw_labels.extend(batch_labels)

             # For reconstruction based models, compute reconstruction error per image
            if self.model_type in ["cae","vae","perceptual","hybrid","ganomaly"]:
                try:
                    out = self.model(x)
                    recon = out[0] if isinstance(out,(tuple,list)) else out
                    recon_al = self._align_tensors(x, recon)
                    if recon_al is not None:
                        # MSE per image
                        err = ((x - recon_al)**2).mean(dim=list(range(1, x.dim())))
                        scores_batch = err.detach().cpu().numpy().reshape(-1).tolist()
                    else:
                        scores_batch = [1e6] * x.size(0)  # if alignment fails then assign large error
                except Exception as e:
                    if debug_print:
                        print(f"Reconstruction scoring failed on batch: {e}")
                    scores_batch = [1e6] * x.size(0)

            else:
                # feature based to get anomaly scores
                try:
                    if self.model_type == "patchcore":
                        scores_batch = self.model.score(x, coreset_ratio=self.coreset_ratio)
                    else:
                        scores_batch = self.model.score(x)
                    scores_batch = np.array(scores_batch).reshape(-1).tolist()
                except Exception as e:
                    if debug_print:
                        print(f"Feature-model scoring failed: {e}")
                    scores_batch = [1e6] * x.size(0)

            self.scores.extend(scores_batch)

        # finalize arrays by turning it into safe numpy arrays
        scores_np = self._safe_scores_array(self.scores)
        labels_np = np.array(self.raw_labels).astype(int)
        n = min(len(labels_np), len(scores_np))
        labels_np = labels_np[:n]
        scores_np = scores_np[:n]

        # compute AUROC
        auroc = float('nan')
        per_class = {}
        try:
            if n == 0:
                if debug_print: print("No samples for AUROC")
            else:
                unique = np.unique(labels_np)
                if set(unique).issubset({0,1}) and len(unique) == 2:
                    # binary case
                    auroc = float(roc_auc_score(labels_np, scores_np))
                    per_class = {"0/1": auroc}
                elif len(unique) == 1:
                    # only single label is present so cannot compute ROC
                    if debug_print: print("Only one label present; AUROC not defined.")
                else:
                    # multiclass so only one vs rest using the same anomaly score for each class
                    aucs = []
                    for cls in unique:
                        y_binary = (labels_np == cls).astype(int)
                        # need both classes present to work
                        if len(np.unique(y_binary)) < 2:
                            if debug_print: print(f"Skipping class {cls} (no positive/negative examples).")
                            continue
                        try:
                            auc_val = float(roc_auc_score(y_binary, scores_np))
                            per_class[int(cls)] = auc_val
                            aucs.append(auc_val)
                        except Exception as e:
                            if debug_print: print(f"AUC failed for class {cls}: {e}")
                    if len(aucs) > 0:
                        auroc = float(np.mean(aucs))
                        per_class["macro_avg"] = auroc
        except Exception as e:
            if debug_print: print(f"AUROC computation exception: {e}")
# 
        if label_mode is None:
            # already binary
            self.labels = labels_np.tolist()
        else:
            #code to map labels to binary where 0 is normal and 1 is anomaly
            self.labels = [0 if int(v) == int(label_mode) else 1 for v in labels_np.tolist()]

        return {"AUROC": auroc, "per_class": per_class, "n_samples": n}

    # Grad-CAM helpers function---
    def _get_gradcam_target_model(self):
        m = self.model
        if hasattr(m, "backbone") and isinstance(m.backbone, nn.Module):
            return m.backbone
        if isinstance(m, nn.Module):
            return m
        return None
    #function to generate gradcam heatmaps
    def generate_gradcam_heatmaps(self, max_per_dataset=None):
        try:
            from Explainable.gradcam import GradCAM
        except Exception as e:
            print(f"Could not import GradCAM: {e}")# error message if gradcam can not be imported
            return

        gradcam_model = self._get_gradcam_target_model()
        if gradcam_model is None:
            print("Grad-CAM skipped: no compatible model.")# error message if gradcam is not compatible with the model
            return

        # code to find and pick last conv
        last_conv = None
        for m in gradcam_model.modules():
            if isinstance(m, nn.Conv2d):
                last_conv = m

        if last_conv is None:
            print("No Conv2d layer found — skipping Grad-CAM.")# error message
            return

        gradcam = GradCAM(gradcam_model)
        try:
            gradcam.register_hooks(last_conv)
        except Exception as e:
            print(f"Could not register Grad-CAM hooks: {e}")# error message
            return

        out_dir = os.path.join(self.output_dir, "gradcam")
        os.makedirs(out_dir, exist_ok=True)# if directory does not exist create one
        max_per_dataset = self.max_gradcam if max_per_dataset is None else int(max_per_dataset)
        count = 0

        for batch_idx, batch in enumerate(tqdm(self.dataloader, desc="Generating Grad-CAM")):
            inputs = batch[0] if isinstance(batch, (list, tuple)) else batch
            if not isinstance(inputs, torch.Tensor):
                try:
                    inputs = torch.stack([transforms.ToTensor()(img) for img in inputs])
                except Exception:
                    continue

            inputs = inputs.to(self.device)
            bs = inputs.size(0)
# clone and require grad so we can backpropagate later
            x_clone = inputs.clone().detach().requires_grad_(True)

            try:
                out = self.model(x_clone)
            except Exception as e:
                print(f"Grad-CAM batch forward failed: {e}")# print error message
                continue

            recon = out[0] if isinstance(out, (tuple, list)) else out
            recon_al = self._align_tensors(x_clone, recon)
            if recon_al is None:
                continue

            loss = ((x_clone - recon_al) ** 2).mean()
            try:
                if isinstance(self.model, nn.Module):
                    self.model.zero_grad()
                loss.backward(retain_graph=False)
            except Exception as e:
                print(f"Grad-CAM backward failed on batch {batch_idx}: {e}")# print error message
                continue

            # activations or gradients come from gradcam instance 
            activations = getattr(gradcam, "activations", None)
            gradients = getattr(gradcam, "gradients", None)
            if activations is None or gradients is None:
                print("Grad-CAM hooks did not capture activations/gradients for this model.")# print error message
                continue

            H, W = inputs.shape[2], inputs.shape[3]
            for i in range(bs):
                if count >= max_per_dataset:
                    gradcam.remove_hooks()
                    return
                a = activations[i:i+1]
                g = gradients[i:i+1]
                cam = None
                try:
                    cam = gradcam.compute_cam(a, g, out_size=(H, W))
                except Exception:
                    cam = None
                if cam is None:
                    try:
                        sample = inputs[i].detach().cpu()
                        cam_fallback = gradcam.generate_heatmap(sample)
                        cam = np.array(cam_fallback) if isinstance(cam_fallback, (list, np.ndarray)) else cam_fallback
                    except Exception:
                        cam = None

                if cam is None:
                    print(f"Could not compute CAM for image {batch_idx * bs + i}")# print error message
                    continue

                try:
                    overlay = gradcam.overlay_heatmap(inputs[i].detach().cpu(), cam)
                    overlay.save(os.path.join(out_dir, f"gradcam_{count}.png"))
                    count += 1
                except Exception as e:
                    print(f"Failed to save Grad-CAM overlay for image {batch_idx * bs + i}: {e}")# print error message
                    continue

        gradcam.remove_hooks()

    # evaluate function to  compute metrics,  Grad-CAM heatmaps and  ROC plot
    def evaluate(self):
        print("Evaluating model...")# print statementshow model is being evaluated
        metrics = self.compute_metrics()
        print(f"Metrics: {metrics}")

        try:
            self.generate_gradcam_heatmaps()
        except Exception as e:
            print(f"Grad-CAM generation error: {e}") # error message

        try:
            scores = np.array(self.scores)
            labels = np.array(self.labels)
            if scores.size > 0 and len(np.unique(labels)) == 2: # if we have binary labels, plot ROC curve
                plot_roc(labels, scores, save_path=os.path.join(self.output_dir, "roc_curve.png"))
            else:
                print("Skipping ROC plot: labels not binary or no scores.")# error message
        except Exception as e:
            print(f"Could not save ROC plot: {e}")# error message

        return metrics
