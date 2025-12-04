import torch
import streamlit as st
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import os

# --- Import your models, GradCAM, and visualization ---
from Models.cae import CAE
from Models.vae import VAE
from Models.ganomaly import GANomaly
from Models.perceptualae import PerceptualAE
from Models.patchcore import PatchCore
from Models.padim import PaDiM
from Models.hybrid_autoencoder import HybridAutoencoder

from Explainable.gradcam import GradCAM
from Visualization.visualization import plot_reconstructions, ensure_CHW, denormalize

# code to Streamlit the UI 
st.title("High-End Image Anomaly Detection System")
st.write("Upload an image to check if it is **Normal or Anomalous** using advanced anomaly detection models.")

# code below is use to upload image 
uploaded_file = st.file_uploader("Choose an image...", type=["png", "jpg", "jpeg"])# choose from image.
model_type = st.selectbox(
    "Select Model",#list of models used in this system.
    [
        "Convolutional Autoencoder (CAE)",
        "Variational Autoencoder (VAE)",
        "GANomaly",
        "Perceptual AE",
        "PatchCore",
        "PaDiM",
        "Hybrid Autoencoder"
    ]
)
threshold = st.slider("Anomaly Threshold", 0.0, 1.0, 0.05, 0.1)# treshold of different values

device = torch.device("cuda" if torch.cuda.is_available() else "cpu") #if statement to use cuda else cpu

# code used to define path to  the models folder 
MODELS_DIR = os.path.join(os.getcwd(), "models")  #for example ./models to access the model function

if uploaded_file is not None:
    # code below is to preprocess the uploaded image 
    img = Image.open(uploaded_file).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((28,28)),  # resize function code use to adjust size if needed per model
        transforms.ToTensor()
    ])
    img_tensor = transform(img).unsqueeze(0).to(device)  # [1,C,H,W]

    # code to Load chosen model and if statement for each model on what to do if chosen
    try:
        if model_type == "Convolutional Autoencoder (CAE)":# if statement for CAE
            model_path = os.path.join(MODELS_DIR, "cae_model.pth")
            model = CAE().to(device)
            model.load_state_dict(torch.load(model_path, map_location=device))
            # --- GradCAM for CAE ---
            gradcam = GradCAM(model)# function to regiter hooks in gradcam
            gradcam.register_hooks(model.encoder[-1])  # change if your last conv layer differs

        elif model_type == "Variational Autoencoder (VAE)": # if statement for VAE
            model_path = os.path.join(MODELS_DIR, "vae_model.pth")
            model = VAE().to(device)
            model.load_state_dict(torch.load(model_path, map_location=device))
            gradcam = GradCAM(model)# function to regiter hooks in gradcam
            gradcam.register_hooks(model.encoder[-1])

        elif model_type == "GANomaly":  # if statement for ganomaly
            model_path = os.path.join(MODELS_DIR, "ganomaly_model.pth")
            model = GANomaly(device=device)
            model.load_state_dict(torch.load(model_path, map_location=device))
            gradcam = GradCAM(model)
            gradcam.register_hooks(model.encoder[-1])# function to regiter hooks in gradcam

        elif model_type == "Perceptual AE": # if statement for perceptual AE
            model_path = os.path.join(MODELS_DIR, "perceptualae_model.pth")
            model = PerceptualAE().to(device)
            model.load_state_dict(torch.load(model_path, map_location=device))
            gradcam = GradCAM(model)
            gradcam.register_hooks(model.encoder[-1]) # function to regiter hooks in gradcam

        elif model_type == "PatchCore": # if statement for patchcore
            model = PatchCore(device=device)
            model.fit([img_tensor])
            gradcam = None  # PatchCore is non-conv, skip GradCAM

        elif model_type == "PaDiM": # if statement for Padim
            model = PaDiM(device=device)
            model.fit([img_tensor])
            gradcam = None

        elif model_type == "Hybrid Autoencoder": # if statement for hybrid autoencoder
            model_path = os.path.join(MODELS_DIR, "hybrid_model.pth")
            model = HybridAutoencoder().to(device)
            model.load_state_dict(torch.load(model_path, map_location=device))
            gradcam = GradCAM(model)
            gradcam.register_hooks(model.encoder[-1])

        else:
            st.error(f"Model {model_type} not supported.")# error message if model is not supported by the system
            st.stop()

    except Exception as e:
        st.error(f"Error loading model: {e}") # error message if model could not be loaded
        st.stop()

    # code for Model inference
    model.eval()
    with torch.no_grad():
        output = model(img_tensor)
        if isinstance(output, tuple):  # code for output like recon, mu, and logvar
            output = output[0]

    # code below is use to compute anomaly score 
    anomaly_score = ((img_tensor - output) ** 2).mean().item()
    st.write(f"### 🧮 Anomaly Score: `{anomaly_score:.4f}`")

    # code below is used for classification to know if image is normal or not
    if anomaly_score > threshold:
        st.warning("Anomalous Image Detected!")
    else:
        st.success("Image is Normal")

    # code below is used for Reconstruction visualization
    st.subheader("Reconstruction Comparison")
    plot_input = ensure_CHW(img_tensor.squeeze(0).cpu())
    plot_output = ensure_CHW(output.squeeze(0).cpu())
    fig = plot_reconstructions(plot_input.unsqueeze(0), plot_output.unsqueeze(0), n=1)
    st.pyplot(fig)

    # code below is used for Heatmap visualization
    st.subheader("Anomaly Heatmap (Reconstruction Error)")
    error_map = (denormalize(plot_input) - denormalize(plot_output)).abs().mean(dim=0)
    fig2 = plt.figure()
    plt.imshow(error_map.cpu().numpy(), cmap="hot")
    plt.axis("off")
    st.pyplot(fig2)

    # code below is used for GradCAM visualization
    if gradcam is not None:
        st.subheader("GradCAM Overlay")
        cam = gradcam.generate_heatmap(img_tensor.squeeze(0).cpu())
        overlay_img = gradcam.overlay_heatmap(img_tensor.squeeze(0).cpu(), cam)
        st.image(overlay_img, caption="GradCAM Overlay", use_column_width=True)
