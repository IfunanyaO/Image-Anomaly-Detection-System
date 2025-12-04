# test_all_model.py (full updated)
import torch
import numpy as np
import matplotlib.pyplot as plt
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

# Select the device GPU if available, otherwise use CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# code below is defining the transformation for MNIST 
transform = transforms.Compose([transforms.ToTensor()])

# Load MNIST training and test datasets
train_dataset = datasets.MNIST(root="./data/mnist", train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root="./data/mnist", train=False, download=True, transform=transform)
# Code below is saying collect 10 "normal" images then label = 0, Collect 10 "anomalous" images then label = 1 and move them to device
normal_images = [img.unsqueeze(0).to(device) for img, label in test_dataset if label == 0][:10]
anomalous_images = [img.unsqueeze(0).to(device) for img, label in test_dataset if label == 1][:10]
# below is the list of model classes and their corresponding weight file paths
models = {
    "CAE": (CAE, "models/cae_model.pth"),
    "VAE": (VAE, "models/vae_model.pth"),
    "GANomaly": (GANomaly, "models/ganomaly_model.pth"),
    "PerceptualAE": (PerceptualAE, "models/perceptualae_model.pth"),
    "PatchCore": (PatchCore, None),
    "PaDiM": (PaDiM, None),
    "HybridAutoencoder": (HybridAutoencoder, "models/hybrid_model.pth")
}
# List to store evaluation results for each model
results_summary = []
# for loop to loop through each model and perform testing
for model_name, (ModelClass, weight_file) in models.items():
    print(f"\nTesting model: {model_name}")
  # here i am handling PatchCore and PaDiM model to use fit instead of loading weights
    if model_name in ["PatchCore", "PaDiM"]:
        model = ModelClass(device=device)  # here i initialize model with device
        try:
            model.fit([img for img in normal_images])# line of code for the model to try fitting on normal images
        except Exception:
            model.fit(train_dataset)  # If it fails then fit on the entire training dataset
    else:
        model = ModelClass().to(device)
        if weight_file is not None and os.path.exists(weight_file):
            try:
                model.load_state_dict(torch.load(weight_file, map_location=device))
            except Exception:
                print(f"Warning: Could not load weights for {model_name}, using untrained model")# Warning for if weight loading fails
        else:
            print(f"Warning: Weight file {weight_file} not found — using untrained model")# warning for If file missing,

    model.eval()  # Setting model to evaluation mode

    def compute_scores(images):#  Function to compute anomaly scores 
        scores = []
        for img in images:
            with torch.no_grad():
                output = model(img)# line of code for Forward pass
                if isinstance(output, tuple):# if statement for some models that return tuples
                    output = output[0]
                score = ((img - output) ** 2).mean().item()# code to calculate the Mean squared error between image and reconstruction
                scores.append(score)
        return scores
 # Code to compute anomaly scores for normal and anomalous samples
    normal_scores = compute_scores(normal_images)
    anomalous_scores = compute_scores(anomalous_images)
 # Code to compute mean scores for summary
    mean_normal = np.mean(normal_scores)
    mean_anomalous = np.mean(anomalous_scores)
# code to save results for summary table
    results_summary.append({
        "Model": model_name,
        "Mean Normal Score": mean_normal,
        "Mean Anomalous Score": mean_anomalous
    })

    # Plot the first normal and anomalous image for reconstructions
    fig, axes = plt.subplots(2, 2, figsize=(6, 6))
  # Code to show the original normal image
    axes[0, 0].imshow(normal_images[0].cpu().squeeze(), cmap='gray')
    axes[0, 0].set_title("Normal Input")
    axes[0, 0].axis('off')
 # line of code to reconstruct normal image
    with torch.no_grad():
        normal_out = model(normal_images[0])
        if isinstance(normal_out, tuple):
            normal_out = normal_out[0]
    axes[0, 1].imshow(normal_out.cpu().squeeze(), cmap='gray')
    axes[0, 1].set_title("Reconstruction")
    axes[0, 1].axis('off')
 # lines of code is to show original anomalous image
    axes[1, 0].imshow(anomalous_images[0].cpu().squeeze(), cmap='gray')
    axes[1, 0].set_title("Anomalous Input")
    axes[1, 0].axis('off')

    with torch.no_grad():
        anomalous_out = model(anomalous_images[0])
        if isinstance(anomalous_out, tuple):
            anomalous_out = anomalous_out[0]
    axes[1, 1].imshow(anomalous_out.cpu().squeeze(), cmap='gray')
    axes[1, 1].set_title("Reconstruction")
    axes[1, 1].axis('off')
#code to show the plot with model name
    plt.suptitle(model_name)
    plt.show()

# Print summary of the final performance
print("\n\n--- Anomaly Detection Summary ---")
print(f"{'Model':20} | {'Mean Normal Score':>15} | {'Mean Anomalous Score':>18}")
print("-" * 60)
for r in results_summary:
    print(f"{r['Model']:20} | {r['Mean Normal Score']:15.4f} | {r['Mean Anomalous Score']:18.4f}")# code to print the summary scores for each model
