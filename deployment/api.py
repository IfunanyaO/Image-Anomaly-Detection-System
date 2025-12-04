from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
import os
import torch
from torchvision import transforms
import matplotlib.pyplot as plt

# --- Import Models ---
from Models.cae import CAE
from Models.vae import VAE
from Models.ganomaly import GANomaly
from Models.perceptualae import PerceptualAE
from Models.patchcore import PatchCore
from Models.padim import PaDiM
from Models.hybrid_autoencoder import HybridAutoencoder

# here i am importing Visualization Utils
from Visualization.visualization import ensure_CHW, denormalize

# here i am importing GradCAM 
try:
    from Explainable.gradcam import GradCAM
except ImportError:
    GradCAM = None

# Next we do the FastAPI Setup 
app = FastAPI(title="Anomaly Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Code to connect to the device and folders 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODELS_DIR = os.path.join(os.getcwd(), "models")  # ./models
TEMP_OUTPUTS = os.path.join(os.getcwd(), "temp_outputs")
os.makedirs(TEMP_OUTPUTS, exist_ok=True)

# First We Load All Models 
models_dict = {}

try:
    # code to handle CAE
    cae_path = os.path.join(MODELS_DIR, "cae_model.pth")
    models_dict["CAE"] = CAE().to(DEVICE)
    models_dict["CAE"].load_state_dict(torch.load(cae_path, map_location=DEVICE))
    models_dict["CAE"].eval()

    # code to handle VAE
    vae_path = os.path.join(MODELS_DIR, "vae_model.pth")
    models_dict["VAE"] = VAE().to(DEVICE)
    models_dict["VAE"].load_state_dict(torch.load(vae_path, map_location=DEVICE))
    models_dict["VAE"].eval()

    # code to handle GANomaly
    ganomaly_path = os.path.join(MODELS_DIR, "ganomaly_model.pth")
    models_dict["GANomaly"] = GANomaly(device=DEVICE)
    models_dict["GANomaly"].load_state_dict(torch.load(ganomaly_path, map_location=DEVICE))
    models_dict["GANomaly"].eval()

    # code to handle Perceptual AE
    pa_path = os.path.join(MODELS_DIR, "perceptualae_model.pth")
    models_dict["PerceptualAE"] = PerceptualAE().to(DEVICE)
    models_dict["PerceptualAE"].load_state_dict(torch.load(pa_path, map_location=DEVICE))
    models_dict["PerceptualAE"].eval()

    # code to handle PatchCore & PaDiM 
    models_dict["PatchCore"] = PatchCore(device=DEVICE)
    models_dict["PaDiM"] = PaDiM(device=DEVICE)

    # code to handle Hybrid Autoencoder
    hybrid_path = os.path.join(MODELS_DIR, "hybrid_model.pth")
    models_dict["HybridAutoencoder"] = HybridAutoencoder().to(DEVICE)
    models_dict["HybridAutoencoder"].load_state_dict(torch.load(hybrid_path, map_location=DEVICE))
    models_dict["HybridAutoencoder"].eval()

except Exception as e:
    print(f"Error loading models: {e}")

# code use for image Transform 
transform = transforms.Compose([
    transforms.Resize((28,28)),  # resize function to adjust the input size of a model
    transforms.ToTensor()
])

# API Endpoints
@app.get("/")
def read_root():
    return {"message": "Anomaly Detection API running!"}

@app.post("/predict/")
async def predict(file: UploadFile = File(...), model_name: str = "CAE"):
    if model_name not in models_dict:
        return {"error": f"Model {model_name} not loaded."}

    # Line of code to read image
    img_bytes = await file.read()
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)  # [1,C,H,W]

    model = models_dict[model_name]

    # this code is to fit models that require minimal demo like PatchCore or PaDiM
    if model_name in ["PatchCore", "PaDiM"]:
        model.fit([img_tensor])  # line of code for minimal fit for demo

    # code is for forward pass 
    model.eval()
    with torch.no_grad():
        output = model(img_tensor)
        if isinstance(output, tuple):
            output = output[0]

    # code below is use to compute anomaly score
    anomaly_score = ((img_tensor - output) ** 2).mean().item()

    # code to save outputs
    recon_tensor = ensure_CHW(output.squeeze(0).cpu())
    orig_tensor = ensure_CHW(img_tensor.squeeze(0).cpu())

    # code below is use for denormalization of image only if needed
    recon_tensor = denormalize(recon_tensor)
    orig_tensor = denormalize(orig_tensor)

    recon_path = os.path.join(TEMP_OUTPUTS, f"reconstruction.png")
    heatmap_path = os.path.join(TEMP_OUTPUTS, f"heatmap.png")

    # code to save reconstruction
    plt.imsave(recon_path, recon_tensor.permute(1,2,0).numpy())
    # code to save heatmap
    error_map = (orig_tensor - recon_tensor).abs().mean(dim=0)
    plt.imsave(heatmap_path, error_map.cpu().numpy(), cmap="hot")

    # code below is the GradCAM for convolutional models
    cam_path = None
    if GradCAM and model_name in ["CAE", "VAE", "PerceptualAE", "HybridAutoencoder"]:
        try:
            gradcam = GradCAM(model=model)
            # the code below is use to register the last convolutional layer hook dynamically
            if hasattr(model, "encoder"):
                gradcam.register_hooks(target_layer=model.encoder[-1])
            elif hasattr(model, "conv_encoder"):
                gradcam.register_hooks(target_layer=model.conv_encoder[-1])
            cam = gradcam.generate_heatmap(img_tensor.squeeze(0))
            overlay = gradcam.overlay_heatmap(img_tensor.squeeze(0), cam)
            cam_path = os.path.join(TEMP_OUTPUTS, "gradcam.png")
            overlay.save(cam_path)
        except Exception as e:
            print(f"GradCAM failed: {e}") # error message if gradcam failed

    return {
        "anomaly_score": anomaly_score,#return anomaly score
        "reconstruction": recon_path,#return recon path
        "heatmap": heatmap_path,#return heatmap path
        "gradcam": cam_path,#return cam path
        "message": f"Processed {file.filename} with model {model_name}"#confirmation message
    }

# The code below is used to download endpoint 
@app.get("/download/{filename}")
def download_file(filename: str):
    file_path = os.path.join(TEMP_OUTPUTS, filename)
    if os.path.exists(file_path):
        return FileResponse(file_path)
    return {"error": "File not found"}
