# main.py
#import all libraries
import argparse
import os
from PIL import Image
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, ConcatDataset, Subset
from torchvision import transforms
from collections import Counter
from torchvision.datasets import ImageFolder
from torchvision import transforms, datasets

# importing all model classes used
from Models.cae import CAE
from Models.vae import VAE
from Models.ganomaly import GANomaly
from Models.perceptualae import PerceptualAE
from Models.hybrid_autoencoder import HybridAutoencoder
from Models.patchcore import PatchCore
from Models.padim import PaDiM

# importing Trainer / Evaluator files and folders
from Training.trainer import Trainer
from Training.evaluator import Evaluator
from Visualization.visualization import plot_roc 
from datasets_loader import get_dataloader

# Helper function
class FolderDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        from torchvision.datasets import ImageFolder
        self.dataset = ImageFolder(root=root_dir, transform=transform)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]# returns image and label pair  

class ChannelRepeatDataset(Dataset):
    """If a dataset produces 1 channel images then we repeat to 3 channels."""
    def __init__(self, dataset, target_channels=3):
        self.dataset = dataset
        self.target_channels = target_channels

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        if img.shape[0] != self.target_channels:
            img = img.repeat(self.target_channels, 1, 1)# code to replicate channels 
        return img, label

# Binary wrapper that converts multiclass labels to binary 
class BinaryLabelWrapper(Dataset):
    def __init__(self, base_dataset, normal_class=None):
        self.base = base_dataset
        self.normal_class = normal_class

        # Code to collect label 
        labels = []
        for i in range(len(self.base)):
            try:
                item = self.base[i]
            except Exception:
                break
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                _, label = item[0], item[1]
                labels.append(int(label))
            else:
                labels.append(0)
        if self.normal_class is None:
            if len(labels) == 0:
                self.normal_class = 0
            else:
                counts = Counter(labels)
                self.normal_class = counts.most_common(1)[0][0]

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        item = self.base[idx]
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            img, label = item[0], int(item[1])
        else:
            img = item
            label = 0
        # convert to binary: 0 = normal, 1 = anomaly
        binary = 0 if label == self.normal_class else 1
        return img, binary

# Main get_dataset function
def get_dataset(name, target_size=(28,28), root_dir="./data", split=None, binary=True):
    transform = transforms.Compose([transforms.Resize(target_size), transforms.ToTensor()])
    name_l = name.lower()

    # MNIST
    if name_l == "mnist":
        train_flag = (split != "test")
        dataset = datasets.MNIST(root=os.path.join(root_dir,"mnist"), train=train_flag, download=True, transform=transform)
        if binary: dataset = BinaryLabelWrapper(dataset, normal_class=0)
        return dataset, 1

    # CIFAR10
    if name_l == "cifar":
        train_flag = (split != "test")
        dataset = datasets.CIFAR10(root=os.path.join(root_dir,"cifar"), train=train_flag, download=True, transform=transform)
        if binary: dataset = BinaryLabelWrapper(dataset, normal_class=0)
        return dataset, 3

    # FashionMNIST
    if name_l == "fashionmnist":
        train_flag = (split != "test")
        dataset = datasets.FashionMNIST(root=os.path.join(root_dir,"fashionmnist"), train=train_flag, download=True, transform=transform)
        if binary: dataset = BinaryLabelWrapper(dataset, normal_class=0)
        return dataset, 1

    # SVHN
    if name_l == "svhn":
        from torchvision.datasets import SVHN
        split_str = 'train' if (split == 'train') else 'test'
        dataset = SVHN(root=os.path.join(root_dir,"svhn"), split=split_str, download=True, transform=transform)
        if binary: dataset = BinaryLabelWrapper(dataset, normal_class=0)
        return dataset, 3

    # STL10
    if name_l == "stl10":
        from torchvision.datasets import STL10
        split_str = 'train' if (split == 'train') else 'test'
        dataset = STL10(root=os.path.join(root_dir,"stl10"), split=split_str, download=True, transform=transform)
        if binary: dataset = BinaryLabelWrapper(dataset, normal_class=0)
        return dataset, 3

    # TinyImageNet 
    if name_l == "tinyimagenet":
        split_dir = split if split else "train"
        dataset_dir = os.path.join(root_dir,"tinyimagenet",split_dir)
        if not os.path.exists(dataset_dir):
            raise FileNotFoundError(f"TinyImageNet folder not found at {dataset_dir}")
        dataset = ImageFolder(root=dataset_dir, transform=transform)
        if binary: dataset = BinaryLabelWrapper(dataset, normal_class=None)
        return dataset, 3

    # MVTec 
    if name_l == "mvtec":
        dataset_dir = os.path.join(root_dir,"mvtec")
        if split:
            split_dir = os.path.join(dataset_dir, split)
            if os.path.exists(split_dir): dataset_dir = split_dir
        if not os.path.exists(dataset_dir):
            raise FileNotFoundError(f"MVTEC dataset folder not found at {dataset_dir}")
        dataset = ImageFolder(root=dataset_dir, transform=transform)
        if binary: dataset = BinaryLabelWrapper(dataset, normal_class=None)
        return dataset, 3

    # Kolektor, CrackForest, DAGM, BTAD 
    if name_l in ("kolektor","crackforest","dagm","btad"):
        dataset_dir = os.path.join(root_dir,name_l)
        if split:
            split_dir = os.path.join(dataset_dir, split)
            if os.path.exists(split_dir): dataset_dir = split_dir
        if not os.path.exists(dataset_dir):
            raise FileNotFoundError(f"{name_l.upper()} dataset folder not found at {dataset_dir}")
        dataset = ImageFolder(root=dataset_dir, transform=transform)
        if binary: dataset = BinaryLabelWrapper(dataset, normal_class=0)
        return dataset, 3

    # KSDD / KSSD
    if name_l in ("ksdd","kssd"):
        dataset_dir = os.path.join(root_dir,"ksdd")
        if not os.path.exists(dataset_dir):
            raise FileNotFoundError(f"KSDD dataset folder not found at {dataset_dir}")

        # Layout: image + label
        class KSDD_Dataset(Dataset):
            def __init__(self, img_dir, label_dir=None, transform=None):
                self.img_dir = img_dir
                self.label_dir = label_dir
                self.transform = transform
                self.img_files = sorted([f for f in os.listdir(img_dir) if not f.startswith('.')])

            def __len__(self):
                return len(self.img_files)

            def __getitem__(self, idx):
                img_path = os.path.join(self.img_dir, self.img_files[idx])
                img = Image.open(img_path).convert("RGB")
                if self.transform: img = self.transform(img)

                # label
                if self.label_dir:
                    label_path = os.path.join(self.label_dir, self.img_files[idx])
                    label_img = Image.open(label_path)
                    label = 1 if np.array(label_img).sum() > 0 else 0
                else:
                    label = 0
                return img, label

        dataset = KSDD_Dataset(os.path.join(dataset_dir,"image"), label_dir=os.path.join(dataset_dir,"label"), transform=transform)
        if binary: dataset = BinaryLabelWrapper(dataset, normal_class=None)
        return dataset, 3

    raise ValueError(f"Dataset '{name}' not supported!")

#function to get dataset
def safe_get_dataset(name, target_size, root_dir="./data", split=None):
    try:
        dataset, channels = get_dataset(name, target_size, root_dir, split)
        return dataset, channels
    except FileNotFoundError as e:
        print(f"Could not load {name.upper()} dataset: {e}")
        return None, None
    except Exception as e:
        print(f"Could not load {name.upper()} dataset: {e}")
        return None, None
# function to load dataset
def get_dataloader(dataset_name, batch_size=32, target_size=(28, 28), root_dir="./data", split="train", max_batches=None):
    from torch.utils.data import DataLoader, Subset
    dataset, channels = safe_get_dataset(dataset_name, target_size, root_dir=root_dir, split=split)
    if dataset is None:
        return None, None

    if max_batches is not None:
        try:
            max_samples = int(max_batches * batch_size)
            max_samples = min(max_samples, len(dataset))
            dataset = Subset(dataset, list(range(max_samples)))
        except Exception:
            pass

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=(split == "train"))
    return loader, channels


# if statement for all the models in the Model factory
def get_model(name, in_channels=3, device=None):
    name_l = name.lower()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    if name_l in ("cae",): # if statement for cae
        return CAE(in_channels=in_channels).to(device)
    if name_l in ("vae",):# if statement for vae
        return VAE(in_channels=in_channels).to(device)
    if name_l in ("ganomaly",):# if statement for ganomaly
        return GANomaly(in_channels=in_channels).to(device)
    if name_l in ("perceptual", "perceptualae"):# if statement for perceptualae
        return PerceptualAE(in_channels=in_channels).to(device)
    if name_l in ("hybrid", "hybrid_autoencoder"):# if statement for hybrid autoencoder
        return HybridAutoencoder().to(device)
    if name_l == "patchcore":# if statement for patchcore
        return PatchCore(device=device, backbone="wide_resnet50_2", coreset_ratio=0.10)
    if name_l == "padim":# if statement for padim
        return PaDiM(device=device, backbone="wide_resnet50_2")
    raise ValueError(f"Unsupported model: {name}")# error message for any model not supported 

# code to run training and  evaluation 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", type=str, nargs="+", default=["mnist", "cifar", "mvtec", "ksdd", "fashionmnist","svhn",
            "kolektor",
            "crackforest",
            "dagm",
            "btad",
            "tinyimagenet",
            "stl10"])# list of all datasets used
    parser.add_argument("--model", type=str, default="cae",
                        help="cae, vae, ganomaly, perceptual, hybrid, patchcore, padim")#list of all models used
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--target_size", type=int, nargs=2, default=[28, 28])
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--root_dir", type=str, default="./data", help="Base directory for datasets")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") #use cpu if cuda unavailable

    # code to Load and Combine Datasets 
    all_datasets = []
    dataset_channels = []
    for dataset_name in args.datasets: #for loop to loop through datasets
        dataset, channels = safe_get_dataset(dataset_name, tuple(args.target_size), root_dir=args.root_dir, split="train")
        if dataset is None:
            continue
        all_datasets.append(dataset)
        dataset_channels.append(channels if channels is not None else 3)

    if len(all_datasets) == 0:
        print("No datasets loaded. Exiting...")# print error message
        exit(1)

    # code below is to decide target channel count but  prefer 3 if any of the dataset is RGB
    target_channels = 3 if any(c == 3 for c in dataset_channels) else 1

    # Helper function to wrap dataset to repeat 1
    def _wrap_channel(dataset, src_channels, target_channels):
        if src_channels == target_channels:
            return dataset
        if src_channels == 1 and target_channels == 3:
            return ChannelRepeatDataset(dataset, target_channels=3)
        # If unexpected mismatch then return dataset but output a warning message
        print(f"Channel mismatch: src={src_channels}, target={target_channels} — dataset left unchanged.")
        return dataset

    # Wrap datasets so they output channel count that is consistent
    wrapped_datasets = []
    for dataset, ch in zip(all_datasets, dataset_channels):
        wrapped_datasets.append(_wrap_channel(dataset, ch, target_channels))

    in_channels = target_channels

    train_loader = DataLoader(ConcatDataset(wrapped_datasets), batch_size=args.batch_size, shuffle=True)# Code to create DataLoader from datasets combined

    # code to nstantiate Model
    model = get_model(args.model, in_channels=in_channels, device=device)

    # Train if model is one of reconstruction-based 
    if args.model in ["cae", "vae", "ganomaly", "perceptual", "hybrid"]:
        trainer = Trainer(model, train_loader, device=device, model_type=args.model, output_dir=args.output_dir)
        trainer.train(epochs=args.epochs)
    elif args.model in ["patchcore", "padim"]:
        try:
            model.fit(train_loader)
        except Exception:
            try:
                model.fit(ConcatDataset(all_datasets))
            except Exception:
                pass

    # Evaluate on each specified dataset & Plot 
    summary = {}
    for dataset_name in args.datasets:
        print(f"\n--- Evaluating on {dataset_name.upper()} ---")
        test_loader, _ = get_dataloader(dataset_name, batch_size=args.batch_size, target_size=tuple(args.target_size), root_dir=args.root_dir, split="test", max_batches=args.max_batches)
        if test_loader is None:
            # code to fallback to full dataset if test split missing
            test_loader, _ = get_dataloader(dataset_name, batch_size=args.batch_size, target_size=tuple(args.target_size), root_dir=args.root_dir, split=None, max_batches=args.max_batches)
            if test_loader is None:
                continue
        all_labels = []

        for _, labels in test_loader:
            # If labels are tensors then convert to NumPy array
            if isinstance(labels, torch.Tensor):
                all_labels.extend(labels.cpu().numpy())
            else:
                # If labels are lists or other iterables
                all_labels.extend(labels)

        print("Collected labels:", all_labels[:20])  # print first 20 to check

        eval_dir = os.path.join(args.output_dir, dataset_name)
        os.makedirs(eval_dir, exist_ok=True) # if directory does not exist create one

        evaluator = Evaluator(model, test_loader, device=device, model_type=args.model, output_dir=eval_dir)
        metrics = evaluator.compute_metrics()
        summary[dataset_name] = metrics

        scores, labels = evaluator.get_scores()
        if scores and labels:
            try:
                plot_roc(scores, labels, save_path=os.path.join(eval_dir, "roc_curve.png"))
            except Exception as e:
                print(f"Could not plot ROC for {dataset_name.upper()}: {e}")# error message
        else:
            print(f"Skipping ROC plotting for {dataset_name.upper()} (no labels/scores available)")# error message

        try:
            evaluator.generate_gradcam_heatmaps()
        except Exception as e:
            print(f"Grad-CAM generation failed for {dataset_name.upper()}: {e}") #error message

    # Print Summary 
    print("\n=== SUMMARY METRICS ===")
    for dataset, met in summary.items():
        print(f"{dataset.upper()}: {met}")
