# download_import_dataset.py
import os
import tarfile
import urllib.request
import subprocess
from torchvision import datasets, transforms
# Base directory for where all the datasets will be stored 
DATA_DIR = "./data"
os.makedirs(DATA_DIR, exist_ok=True)# if directory does not exist create one

# code to download a file from a URL
def download_file(url, dst_path):
    print(f"Downloading {url} → {dst_path}")
    urllib.request.urlretrieve(url, dst_path) # code to download file to destination path

#code to extract files
def extract_tar(file_path, extract_to):
    print(f"Extracting {file_path} → {extract_to}")
    with tarfile.open(file_path, "r:*") as tar:
        tar.extractall(path=extract_to)

#code to download and prepare MNIST dataset
def setup_mnist():
    print("Setting up MNIST dataset...")
    datasets.MNIST(root=os.path.join(DATA_DIR, "mnist"), train=True, download=True, transform=transforms.ToTensor())
    datasets.MNIST(root=os.path.join(DATA_DIR, "mnist"), train=False, download=True, transform=transforms.ToTensor())
    print("MNIST ready!")

 # code to download and prepare CIFAR-10 dataset for use
def setup_cifar():
    print("Setting up CIFAR-10 dataset...")
    datasets.CIFAR10(root=os.path.join(DATA_DIR, "cifar"), train=True, download=True, transform=transforms.ToTensor())
    datasets.CIFAR10(root=os.path.join(DATA_DIR, "cifar"), train=False, download=True, transform=transforms.ToTensor())
    print("CIFAR-10 ready!")

# code to setup MVTec AD dataset
def setup_mvtec():
    mvtec_dir = os.path.join(DATA_DIR, "mvtec")
    os.makedirs(mvtec_dir, exist_ok=True)

    print("Setting up MVTec AD dataset...")
    print("NOTE: MVTec AD requires manual download due to license.")
    print("Visit: https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads")
    print(f"Once downloaded, extract the contents into: {mvtec_dir}")
    print("Then rerun your training script.")

# code to downloadand set up  KSDD/KSSD dataset via Kaggle API
def setup_ksdd_with_kaggle(kaggle_dataset="murillobouzon/kssd2025-kidney-stone-segmentation-dataset"):
   
    out_dir = os.path.join(DATA_DIR, "ksdd")
    os.makedirs(out_dir, exist_ok=True)
    print("Attempting to download KSDD using kaggle CLI (requires kaggle and API token).")
    try:
        subprocess.run(["kaggle", "datasets", "download", "-d", kaggle_dataset, "-p", out_dir, "--unzip"], check=True)
        print("KSDD downloaded and extracted to:", out_dir)
    except FileNotFoundError:
        print("kaggle CLI not found. Install it via `pip install kaggle` and ensure ~/.kaggle/kaggle.json is set.")
    except subprocess.CalledProcessError as e:
        print("kaggle CLI failed:", e)


if __name__ == "__main__":
    setup_mnist()# Download MNIST
    setup_cifar()# Download CIFAR-10
    setup_mvtec()
    print("\nIf you want the KSDD dataset downloaded automatically, run setup_ksdd_with_kaggle() after configuring kaggle CLI.")
