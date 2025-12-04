from collections import Counter
import os
import glob
from PIL import Image
import numpy as np
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision import transforms
from torchvision.datasets import MNIST, CIFAR10, SVHN, FashionMNIST, STL10

# code for Binary label wrapper to wrap all the dataset so as to converts multi class datasets into binary
class BinaryLabelWrapper(Dataset):
    def __init__(self, base_dataset, normal_class=None):
        self.base = base_dataset  # The original dataset
        self.normal_class = normal_class
        labels = []  # code to store all labels
        for i in range(len(self.base)):
            item = self.base[i]
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                labels.append(int(item[1]))
            else:
                labels.append(0) # if there is no label then assume class is 0
        if normal_class is None:# If there is no normal class provided then pick the most frequent class
            counts = Counter(labels)
            self.normal_class = counts.most_common(1)[0][0]

    def __len__(self):
        return len(self.base) # length of the dataset

    def __getitem__(self, idx):
        item = self.base[idx]   # code to get sample
        if isinstance(item, (tuple, list)) and len(item) >= 2: # Extract image and label
            img, label = item[0], int(item[1])
        else:
            img = item
            label = 0
        return img, 0 if label == self.normal_class else 1 # Return binary label

# Code for hannel repeat wrapper
class ChannelRepeatDataset(Dataset):
    def __init__(self, dataset, target_channels=3):
        self.dataset = dataset
        self.target_channels = target_channels

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, label = self.dataset[idx]  # Get sample
        if img.shape[0] != self.target_channels:
            img = img.repeat(self.target_channels, 1, 1)
        return img, label

# MNIST dataset
class MNISTDataset(Dataset):
    def __init__(self, train=True, root="./data", transform=None):
        transform = transform or transforms.ToTensor()
        self.data = MNIST(root=os.path.join(root, "MNIST"),
                          train=train, download=True, transform=transform)
    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx]

# function for the CIFAR dataset
class CIFARDataset(Dataset):
    def __init__(self, train=True, root="./data", transform=None):
        transform = transform or transforms.ToTensor()
        self.data = CIFAR10(root=os.path.join(root, "cifar"),
                            train=train, download=True, transform=transform)
    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx]

# function for the SVHN dataset
class SVHNDataset(Dataset):
    def __init__(self, root="./data", split="train", transform=None):
        transform = transform or transforms.ToTensor()
        self.data = SVHN(root=os.path.join(root, "svhn"),
                         split=split, download=True, transform=transform)
    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx]

# function for the FashionMNIST dataset
class FashionMNISTDataset(Dataset):
    def __init__(self, train=True, root="./data", transform=None):
        transform = transform or transforms.ToTensor()
        self.data = FashionMNIST(root=os.path.join(root, "fashionmnist"),
                                 train=train, download=True, transform=transform)
    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx]

# function for the STL10 dataset
class STL10Dataset(Dataset):
    def __init__(self, root="./data", split="train", transform=None, normal_class=None):
        transform = transform or transforms.ToTensor()
        self.dataset = STL10(root=os.path.join(root, "stl10"),
                             split=split, download=True, transform=transform)
        self.normal_class = normal_class
    def __len__(self): return len(self.dataset)
    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        if self.normal_class is not None:
            label = 0 if label == self.normal_class else 1
        return img, label

# function for the MVTec dataset
class MVTecDataset(Dataset):
    def __init__(self, root_dir, category, split="train", transform=None):
        self.transform = transform or transforms.Compose([
            transforms.Resize((256, 256)), transforms.ToTensor()
        ])
        base = os.path.join(root_dir, category, split)
        if not os.path.isdir(base):
            raise FileNotFoundError(f"MVTec folder missing: {base}")
        self.paths, self.labels = [], []
        for defect in sorted(os.listdir(base)):
            defect_path = os.path.join(base, defect)
            if not os.path.isdir(defect_path): continue
            imgs = [os.path.join(defect_path, f) for f in os.listdir(defect_path)
                    if f.lower().endswith(("png", "jpg", "jpeg", "bmp"))]
            if not imgs: continue
            label = 0 if defect.lower() == "good" else 1
            self.paths.extend(imgs)
            self.labels.extend([label]*len(imgs))
    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), self.labels[idx]

# function for the KSDD dataset
class KSDDDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.transform = transform or transforms.Compose([
            transforms.Resize((256,256)), transforms.ToTensor()
        ])
        self.img_dir = os.path.join(root_dir, "image")
        self.label_dir = os.path.join(root_dir, "label")
        self.img_files = sorted([f for f in os.listdir(self.img_dir)
                                 if f.lower().endswith(("png","jpg","jpeg","bmp"))])
        self.label_files = sorted([f for f in os.listdir(self.label_dir)
                                   if f.lower().endswith(("png","jpg","jpeg","bmp"))])
        if len(self.img_files) == 0: raise ValueError("No KSDD images found")
        if len(self.img_files) != len(self.label_files): raise ValueError("Images and labels mismatch!")
    def __len__(self): return len(self.img_files)
    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.img_dir, self.img_files[idx])).convert("RGB")
        label_img = Image.open(os.path.join(self.label_dir, self.label_files[idx])).convert("L")
        label = 1 if np.array(label_img).sum() > 0 else 0
        return self.transform(img), label

# function for the KolektorSDD dataset
class KolektorSDDDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.transform = transform or transforms.Compose([
            transforms.Resize((256,256)), transforms.ToTensor()
        ])
        img_dir = os.path.join(root_dir, "KolektorSDD", "img")
        files = [f for f in os.listdir(img_dir) if f.lower().endswith(("png","jpg","jpeg","bmp"))]
        if len(files) == 0: raise ValueError("KolektorSDD: No images found")
        self.path = os.path.join(img_dir, files[0])
    def __len__(self): return 1
    def __getitem__(self, idx):
        img = Image.open(self.path).convert("RGB")
        return self.transform(img), 1

# function for the CrackForestDataset
class CrackForestDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.transform = transform or transforms.Compose([
            transforms.Resize((256,256)), transforms.ToTensor()
        ])
        self.img_dir = os.path.join(root_dir, "crackforest", "image")
        self.gt_dir = os.path.join(root_dir, "crackforest", "groundTruth")
        self.images = sorted([f for f in os.listdir(self.img_dir) if f.lower().endswith(("png","jpg","jpeg","bmp"))])
        self.masks = sorted([f for f in os.listdir(self.gt_dir) if f.lower().endswith(("png","jpg","jpeg","bmp"))])
        if len(self.images) == 0: raise ValueError("CrackForest: no images found")
        if len(self.images) != len(self.masks): raise ValueError("CrackForest image/mask mismatch")
    def __len__(self): return len(self.images)
    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.img_dir, self.images[idx])).convert("RGB")
        mask = Image.open(os.path.join(self.gt_dir, self.masks[idx])).convert("L")
        label = 1 if np.array(mask).sum() > 0 else 0
        return self.transform(img), label

# function for the DAGMDataset
class DAGMDataset(Dataset):
    def __init__(self, root_dir, class_id="Class1", split="Train", transform=None):
        self.transform = transform or transforms.Compose([
            transforms.Resize((256,256)), transforms.ToTensor()
        ])
        class_path = os.path.join(root_dir, class_id, split)
        if not os.path.isdir(class_path): raise FileNotFoundError(f"DAGM missing: {class_path}")
        self.images = []
        self.labels = []
        files = sorted([f for f in os.listdir(class_path) if f.lower().endswith(("png","jpg","jpeg","bmp"))])
        for f in files:
            self.images.append(os.path.join(class_path, f))
            # Simple label: 1 if "_defect" in name else 0
            self.labels.append(1 if "defect" in f.lower() else 0)
    def __len__(self): return len(self.images)
    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert("RGB")
        return self.transform(img), self.labels[idx]

# function for the BTADDataset
class BTADDataset(Dataset):
    def __init__(self, root_dir, split="train", transform=None):
        self.transform = transform or transforms.Compose([
            transforms.Resize((256,256)), transforms.ToTensor()
        ])
        good = sorted(glob.glob(os.path.join(root_dir, split, "good","*.*")))
        bad = sorted(glob.glob(os.path.join(root_dir, split, "bad","*.*")))
        self.images = good + bad
        self.labels = [0]*len(good) + [1]*len(bad)
    def __len__(self): return len(self.images)
    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert("RGB")
        return self.transform(img), self.labels[idx]

# function for the TinyImageNetDataset
class TinyImageNetDataset(Dataset):
    def __init__(self, root, split="train", normal_class="n01443537", transform=None):
        self.transform = transform or transforms.Compose([transforms.Resize((256,256)), transforms.ToTensor()])
        self.images, self.labels = [], []
        split_dir = os.path.join(root, split)
        class_folders = sorted(os.listdir(split_dir))
        for cls in class_folders:
            folder = os.path.join(split_dir, cls, "images")
            imgs = sorted(glob.glob(os.path.join(folder,"*.*")))
            label = 0 if cls==normal_class else 1
            self.images.extend(imgs)
            self.labels.extend([label]*len(imgs))
    def __len__(self): return len(self.images)
    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert("RGB")
        return self.transform(img), self.labels[idx]

# GET DATALOADER
def get_dataloader(dataset_name="mnist", batch_size=64, train=True, root_dir="./data", **kwargs):
    dataset_name = dataset_name.lower()
    split = "train" if train else "test"
    transform = kwargs.get("transform", transforms.ToTensor())

    if dataset_name == "mnist": # if statement for mnist
        dataset = MNISTDataset(train=train, root=root_dir, transform=transform)
    elif dataset_name == "cifar":# if statement for cifar
        dataset = CIFARDataset(train=train, root=root_dir, transform=transform)
    elif dataset_name == "fashionmnist":# if statement for fashion mnist
        dataset = FashionMNISTDataset(train=train, root=root_dir, transform=transform)
    elif dataset_name == "svhn":# if statement for svhn
        dataset = SVHNDataset(root=root_dir, split=split, transform=transform)
    elif dataset_name == "stl10":# if statement for stl10
        dataset = STL10Dataset(root=root_dir, split=split, transform=transform, normal_class=kwargs.get("normal_class"))
    elif dataset_name == "mvtec":# if statement for mvtec
        mv_root = os.path.join(root_dir, "mvtec")
        category = kwargs.get("category")
        if category:
            categories = [category]
        else:
            categories = [d for d in os.listdir(mv_root) if os.path.isdir(os.path.join(mv_root,d))]
        dataset = ConcatDataset([MVTecDataset(mv_root, c, split=split, transform=transform) for c in categories])
    elif dataset_name in ("ksdd","kssd"):# if statement for ksdd
        dataset = KSDDDataset(root_dir=os.path.join(root_dir,"ksdd"), transform=transform)
    elif dataset_name == "kolektor":# if statement for kolektor
        dataset = KolektorSDDDataset(root_dir=root_dir, transform=transform)
    elif dataset_name == "crackforest":# if statement for crackforest
        dataset = CrackForestDataset(root_dir=root_dir, transform=transform)
    elif dataset_name == "dagm":# if statement for dagm
        dataset = DAGMDataset(root_dir=os.path.join(root_dir,"DAGM"),
                              class_id=kwargs.get("class_id","Class1"),
                              split="Train",
                              transform=transform)
    elif dataset_name == "btad":# if statement for btad
        dataset = BTADDataset(root_dir=os.path.join(root_dir,"btad"), split=split, transform=transform)
    elif dataset_name == "tinyimagenet":# if statement for tinyimagenet
        dataset = TinyImageNetDataset(root=os.path.join(root_dir,"tiny-imagenet"),
                                      split=split,
                                      normal_class=kwargs.get("normal_class","n01443537"),
                                      transform=transform)
    else:
        raise ValueError(f"Dataset {dataset_name} not supported!")

    return DataLoader(dataset, batch_size=batch_size, shuffle=train)  # Return PyTorch dataloader
