# evaluate_all_model_with_figures.py 
#import all libraries and models
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from torchvision import datasets, transforms
from Models.cae import CAE
from Models.vae import VAE
from Models.ganomaly import GANomaly
from Models.perceptualae import PerceptualAE
from Models.patchcore import PatchCore
from Models.padim import PaDiM
from Models.hybrid_autoencoder import HybridAutoencoder
from Visualization.visualization import plot_reconstructions
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # Select device GPU otherwise CPU)

# load MNIST Dataset
transform = transforms.Compose([transforms.ToTensor()])
train_dataset = datasets.MNIST(root="./data/mnist", train=True, download=True, transform=transform)# Downloading and loading MNIST training data
test_dataset = datasets.MNIST(root="./data/mnist", train=False, download=True, transform=transform)# Downloading and loading MNIST testing data

#code below is saying select 50 normal images which is label 0 and 50 anomalous images label 1
normal_images = []  # Store normal images
anomalous_images = [] # Store anomalous images
labels = [] # Store label 0 and 1 for my case
# for loop to loop through test dataset to collect images
for img, label in test_dataset:
    if label == 0 and len(normal_images) < 50:
        normal_images.append(img.unsqueeze(0).to(device))
        labels.append(0)
    elif label == 1 and len(anomalous_images) < 50:
        anomalous_images.append(img.unsqueeze(0).to(device))
        labels.append(1)
    if len(normal_images) >= 50 and len(anomalous_images) >= 50:
        break
# nect we will combine both normal and anomalous images for evaluation
test_images = normal_images + anomalous_images
labels = np.array(labels)

# List of Models and their file path
models = {
    "CAE": (CAE, "models/cae_model.pth"),
    "VAE": (VAE, "models/vae_model.pth"),
    "GANomaly": (GANomaly, "models/ganomaly_model.pth"),
    "PerceptualAE": (PerceptualAE, "models/perceptualae_model.pth"),
    "PatchCore": (PatchCore, None),
    "PaDiM": (PaDiM, None),
    "HybridAutoencoder": (HybridAutoencoder, "models/hybrid_model.pth")
}
# here i am creating folder that will be used for saving evaluation plots
os.makedirs("evaluation_figures", exist_ok=True)
plt.figure(figsize=(10, 8)) # Prepare a figure for plotting ROC curves
summary = [] # code to stores summary results 

for model_name, (ModelClass, weight_file) in models.items(): #for loop to evaluate each model
    print(f"\nEvaluating {model_name}")

    # Load model
    if model_name in ["PatchCore", "PaDiM"]:
        model = ModelClass(device=device)
        
        try:
            # If fit accepts a dataloader
            model.fit(train_dataset)
        except Exception:
            # fallback to smaller list if it does not
            model.fit([img for img in normal_images])
    else:
        model = ModelClass().to(device)
        if weight_file is not None and os.path.exists(weight_file):
            try:
                model.load_state_dict(torch.load(weight_file, map_location=device))
            except Exception as e:
                print(f" Warning: Could not load weights for {model_name}: {e} — using untrained model")
        else:
            print(f" Warning: Weight file for {model_name} not found at {weight_file} — using untrained model")

    model.eval()  # code to set to evaluation mode

    # Code to compute anomaly scores for the images tested
    scores = []
    for img in test_images:
        with torch.no_grad():
            out = model(img) # Forward pass
            if isinstance(out, tuple):  # Some models return tupile
                out = out[0]
            score = ((img - out) ** 2).mean().item()  #line of code to calculate the reconstruction error
            scores.append(score)
    scores = np.array(scores) # Code to convert to numpy array

    # Code to compute ROC curve
    try:
        fpr, tpr, _ = roc_curve(labels, scores)
        roc_auc = auc(fpr, tpr)
    except Exception:
        fpr, tpr = [0,1], [0,1]  #line of code to handle fallback if ROC cannot be computed
        roc_auc = float('nan')

    summary.append((model_name, np.mean(scores[labels == 0]) if np.any(labels==0) else float('nan'),  #Line of code to store summary metrics
                    np.mean(scores[labels == 1]) if np.any(labels==1) else float('nan'), roc_auc))

    # code to plot ROC curve
    plt.plot(fpr, tpr, label=f"{model_name} (AUC = {roc_auc:.2f})")

    # coded to save reconstruction + heatmap for first normal & anomalous image
    normal_img = normal_images[0]
    anomalous_img = anomalous_images[0]

    # Forward pass code for reconstruction
    with torch.no_grad():
        normal_out = model(normal_img)
        anomalous_out = model(anomalous_img)
        if isinstance(normal_out, tuple):
            normal_out = normal_out[0]
        if isinstance(anomalous_out, tuple):
            anomalous_out = anomalous_out[0]

    # code to save and plot reconstruction figures
    fig1 = plot_reconstructions(normal_img.cpu(), normal_out.cpu(), n=1)
    fig2 = plot_reconstructions(anomalous_img.cpu(), anomalous_out.cpu(), n=1)
    fig1.savefig(f"evaluation_figures/{model_name}_normal_reconstruction.png")
    fig2.savefig(f"evaluation_figures/{model_name}_anomalous_reconstruction.png")
    plt.close(fig1)
    plt.close(fig2)

    # code to save and plot heatmaps 
    inp = normal_img.cpu().squeeze() # Normal image heatmap
    outp = normal_out.cpu().squeeze()
    err_map = (inp - outp).abs().mean(dim=0).numpy()
    plt.imsave(f"evaluation_figures/{model_name}_normal_heatmap.png", err_map, cmap="hot")

    inp = anomalous_img.cpu().squeeze()# Anomalous image heatmap
    outp = anomalous_out.cpu().squeeze()
    err_map = (inp - outp).abs().mean(dim=0).numpy()
    plt.imsave(f"evaluation_figures/{model_name}_anomalous_heatmap.png", err_map, cmap="hot")

# Save final ROC curves figure for all models
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves for All Models")
plt.legend(loc="lower right")
plt.savefig("evaluation_figures/roc_curves_all_models.png")
plt.close()

# print Summary table
print("\n--- Anomaly Score Summary ---")
print(f"{'Model':20} | {'Mean Normal':>12} | {'Mean Anomalous':>14} | {'ROC AUC':>8}")
print("-" * 65)
for r in summary:
    model_name, mean_norm, mean_anom, auc_score = r
    print(f"{model_name:20} | {mean_norm:12.4f} | {mean_anom:14.4f} | {auc_score:8.4f}")

print("\n All figures saved in folder 'evaluation_figures'.")
