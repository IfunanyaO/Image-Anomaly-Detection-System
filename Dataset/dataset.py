from collections import Counter
import glob
import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision import transforms
import numpy as np
from torchvision.datasets import MNIST, CIFAR10, SVHN, FashionMNIST, STL10


# Function for Binary label wrapper to wrap all the dataset to be binary of 0 and 1 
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
        if normal_class is None: # If there is no normal class provided then pick the most frequent class
            counts = Counter(labels)
            self.normal_class = counts.most_common(1)[0][0]

    def __len__(self):
        return len(self.base) #length of the dataset

    def __getitem__(self, idx):
        item = self.base[idx]# code to get sample
        if isinstance(item, (tuple, list)) and len(item) >= 2:# Extract image and label
            img, label = item[0], int(item[1])
        else:
            img = item
            label = 0
        return img, 0 if label == self.normal_class else 1 # Return binary label


# Function for channel repeat wrapper
class ChannelRepeatDataset(Dataset):
    def __init__(self, dataset, target_channels=3):
        self.dataset = dataset
        self.target_channels = target_channels

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, label = self.dataset[idx] # Get sample
        if img.shape[0] != self.target_channels:
            img = img.repeat(self.target_channels, 1, 1)
        return img, label

#function for the Mnist dataset
class MNISTDataset(Dataset):
    def __init__(self, train=True, root="./data", transform=None):
        transform = transform or transforms.ToTensor()
        self.data = MNIST(root=root, train=train, download=True, transform=transform)

    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx]

#function for the CIFAR dataset
class CIFARDataset(Dataset):
    def __init__(self, train=True, root="./data", transform=None):
        transform = transform or transforms.ToTensor()
        self.data = CIFAR10(root=root, train=train, download=True, transform=transform)

    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx]

#function for the FashionMNIST dataset
class FashionMNISTDataset(Dataset):
    def __init__(self, train=True, root="./data", transform=None):
        transform = transform or transforms.ToTensor()
        self.data = FashionMNIST(root=root, train=train, download=True, transform=transform)

    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx]

#function for the SVHN dataset
class SVHNDataset(Dataset):
    def __init__(self, split="train", root="./data", transform=None):
        transform = transform or transforms.ToTensor()
        self.data = SVHN(root=root, split=split, download=True, transform=transform)

    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx]

#function for the STL10 dataset
class STL10Dataset(Dataset):
    def __init__(self, root="./data", split="train", transform=None, normal_class=None):
        transform = transform or transforms.ToTensor()
        self.dataset = STL10(root=root, split=split, download=True, transform=transform)
        self.normal_class = normal_class

    def __len__(self): return len(self.dataset)
    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        if self.normal_class is not None:
            label = 0 if label == self.normal_class else 1
        return img, label

#function for the MVTec dataset
class MVTecDataset(Dataset):
    def __init__(self, root_dir, category, split="train", transform=None):
        self.transform = transform or transforms.Compose([transforms.Resize((256,256)), transforms.ToTensor()])
        base = os.path.join(root_dir, category, split)
        if not os.path.isdir(base):
            raise FileNotFoundError(f"MVTec folder missing: {base}")
        self.paths, self.labels = [], []
        for defect in sorted(os.listdir(base)):
            defect_path = os.path.join(base, defect)
            if not os.path.isdir(defect_path): continue
            imgs = [os.path.join(defect_path,f) for f in os.listdir(defect_path)
                    if f.lower().endswith(("jpg","png","jpeg","bmp"))]
            if not imgs: continue
            label = 0 if defect.lower() == "good" else 1
            self.paths.extend(imgs)
            self.labels.extend([label]*len(imgs))

    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform: img = self.transform(img)
        return img, self.labels[idx]

#function for the KSDD dataset
class KSDDDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.transform = transform or transforms.Compose([transforms.Resize((256,256)), transforms.ToTensor()])
        self.img_dir = os.path.join(root_dir, "image")
        self.label_dir = os.path.join(root_dir, "label")
        self.img_files = sorted([f for f in os.listdir(self.img_dir) if f.lower().endswith(("jpg","png","jpeg","bmp"))])
        self.label_files = sorted([f for f in os.listdir(self.label_dir) if f.lower().endswith(("jpg","png","jpeg","bmp"))])
        if len(self.img_files) == 0: raise ValueError("No images found")
        if len(self.img_files) != len(self.label_files): raise ValueError("Images and labels mismatch!")

    def __len__(self): return len(self.img_files)
    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.img_dir, self.img_files[idx])).convert("RGB")
        label_img = Image.open(os.path.join(self.label_dir, self.label_files[idx])).convert("L")
        label = 1 if np.array(label_img).sum() > 0 else 0
        if self.transform: img = self.transform(img)
        return img, label

# function for the KolektorSDD dataset
class KolektorSDDDataset(Dataset):
    def __init__(self, root_dir, split="train", transform=None):
        self.transform = transform or transforms.ToTensor()
        base = os.path.join(root_dir, split)
        good = sorted(glob.glob(os.path.join(base,"good","*.*")))
        bad = sorted(glob.glob(os.path.join(base,"defect","*.*")))
        self.paths = good + bad
        self.labels = [0]*len(good) + [1]*len(bad)

    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform: img = self.transform(img)
        return img, self.labels[idx]

# function for the CrackForestDataset
class CrackForestDataset(Dataset):
    def __init__(self, root_dir, split="train", transform=None):
        self.transform = transform or transforms.ToTensor()
        if split=="train":
            imgs = glob.glob(os.path.join(root_dir,"train","*.*"))
            self.paths = imgs
            self.labels = [0]*len(imgs)
        else:
            good = glob.glob(os.path.join(root_dir,"test","good","*.*"))
            bad = glob.glob(os.path.join(root_dir,"test","crack","*.*"))
            self.paths = sorted(good+bad)
            self.labels = [0]*len(good)+[1]*len(bad)

    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform: img = self.transform(img)
        return img, self.labels[idx]

# function for the DAGMDataset
class DAGMDataset(Dataset):
    def __init__(self, root_dir, category=1, split="train", transform=None):
        self.transform = transform or transforms.ToTensor()
        if split=="train":
            folder = os.path.join(root_dir, f"Class{category}", "Train")
            imgs = sorted(glob.glob(os.path.join(folder,"*.*")))
            self.paths = imgs
            self.labels = [0]*len(imgs)
        else:
            good = sorted(glob.glob(os.path.join(root_dir,f"Class{category}/Test/good","*.*")))
            bad = sorted(glob.glob(os.path.join(root_dir,f"Class{category}/Test/defective","*.*")))
            self.paths = good+bad
            self.labels = [0]*len(good)+[1]*len(bad)

    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform: img = self.transform(img)
        return img, self.labels[idx]

# function for the BTADDataset
class BTADDataset(Dataset):
    def __init__(self, root_dir, split="train", transform=None):
        self.transform = transform or transforms.ToTensor()
        good = sorted(glob.glob(os.path.join(root_dir, split, "good","*.*")))
        bad = sorted(glob.glob(os.path.join(root_dir, split, "bad","*.*")))
        self.paths = good+bad
        self.labels = [0]*len(good)+[1]*len(bad)

    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform: img = self.transform(img)
        return img, self.labels[idx]

# function for the TinyImageNetDataset
class TinyImageNetDataset(Dataset):
    def __init__(self, root_dir, split="train", normal_class="n01443537", transform=None):
        self.transform = transform or transforms.ToTensor()
        self.paths, self.labels = [], []
        split_dir = os.path.join(root_dir, split)
        classes = sorted(os.listdir(split_dir))
        for cls in classes:
            folder = os.path.join(split_dir, cls, "images")
            imgs = sorted(glob.glob(os.path.join(folder,"*.*")))
            label = 0 if cls==normal_class else 1
            self.paths.extend(imgs)
            self.labels.extend([label]*len(imgs))

    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform: img = self.transform(img)
        return img, self.labels[idx]



# Function to get the dataset
def get_dataloader(dataset_name="mnist", batch_size=64, train=True, **kwargs):
    split = "train" if train else "test"
    transform = kwargs.get("transform", None)
    root_dir = kwargs.get("root_dir", "./data")

    dataset_name = dataset_name.lower()
    if dataset_name == "mnist": # if statement for mnist
        dataset = MNISTDataset(train=train, root=root_dir, transform=transform)
    elif dataset_name == "cifar": # if statement for cifar
        dataset = CIFARDataset(train=train, root=root_dir, transform=transform)
    elif dataset_name == "fashionmnist": # if statement for fashion mnist
        dataset = FashionMNISTDataset(train=train, root=root_dir, transform=transform)
    elif dataset_name == "svhn":# if statement for svhn
        dataset = SVHNDataset(split=split, root=root_dir, transform=transform)
    elif dataset_name == "stl10":# if statement for stl10
        normal_class = kwargs.get("normal_class", None)
        dataset = STL10Dataset(root=root_dir, split=split, transform=transform, normal_class=normal_class)
    elif dataset_name == "mvtec":# if statement for mvtec
        category = kwargs.get("category", "bottle")
        dataset = MVTecDataset(root_dir=root_dir, category=category, split=split, transform=transform)
    elif dataset_name == "ksdd":# if statement for ksdd
        dataset = KSDDDataset(root_dir=root_dir, transform=transform)
    elif dataset_name == "kolektor":# if statement for kolektor
        dataset = KolektorSDDDataset(root_dir=root_dir, split=split, transform=transform)
    elif dataset_name == "crackforest":# if statement for crackforest
        dataset = CrackForestDataset(root_dir=root_dir, split=split, transform=transform)
    elif dataset_name == "dagm":# if statement for dagm
        category = kwargs.get("category", 1)
        dataset = DAGMDataset(root_dir=root_dir, category=category, split=split, transform=transform)
    elif dataset_name == "btad": # if statement for btad
        dataset = BTADDataset(root_dir=root_dir, split=split, transform=transform)
    elif dataset_name == "tinyimagenet":# if statement for tinyimagenet
        normal_class = kwargs.get("normal_class", "n01443537")
        dataset = TinyImageNetDataset(root_dir=root_dir, split=split, normal_class=normal_class, transform=transform)
    else:
        raise ValueError(f"Dataset {dataset_name} not supported!")

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=train)
    return loader # return loader
