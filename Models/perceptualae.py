# Models/perceptualae.py
# import all libraries
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
# ImageNet normalization of mean values 
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1)
#class for PerceptualLoss
class PerceptualLoss(nn.Module):
    def __init__(self, layers=[3, 8, 15], weights=[1.0, 0.75, 0.5]):
        super().__init__()
        vgg = models.vgg16(pretrained=True).features.eval()
        self.selected = layers #code to store selected layers indices
        self.weights = weights #code to store weights for each selected layer
        self.vgg = vgg  # code to save the model refrence
        for p in self.vgg.parameters():# for loop to disable gradient computation for VGG
            p.requires_grad = False
# code to normalize input using ImageNet statistics
    def normalize(self, x):
        return (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)
# function for forward pass
    def forward(self, input, target):
        x = self.normalize(input) # Normalize input image 
        y = self.normalize(target)# Normalize target image
        loss = 0.0 # initializing perceptual loss
        for i, layer in enumerate(self.vgg):# for loop to pass images through each VGG layer
            x = layer(x)# forward input
            y = layer(y)# forward target
            if i in self.selected:  # If current layer index is one of the selected layers
                w = self.weights[self.selected.index(i)]# then get the weight
                loss = loss + w * F.l1_loss(x, y)
        return loss  # Return final perceptual loss value
# encoder class
class Encoder(nn.Module):
    def __init__(self, in_channels=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=2, padding=1),#first convolution
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), # second convolution
            nn.ReLU(inplace=True),
            # pool to ensure fixed spatial feature size
            nn.AdaptiveAvgPool2d((8, 8)),
            nn.Flatten()#code to flatten image into a single vector
        )
        self.fc = nn.Linear(64 * 8 * 8, 128)

    def forward(self, x):
        x = self.features(x)# code to extract convolution features
        x = self.fc(x)# # Code to convert to latent embedding
        return x
# decoder class
class Decoder(nn.Module):
    def __init__(self, out_channels=3):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(128, 64 * 8 * 8),# code to map latent vector back to feature map
            nn.ReLU(inplace=True),
            nn.Unflatten(1, (64, 8, 8)), # Unflatten vector into feature map
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),# first upsampling
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, out_channels, kernel_size=3, stride=2, padding=1, output_padding=1),#second upsampling
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.decoder(x) # Pass latent vector through decoder
#function of the full autoencoder for the class PerceptualAE
class PerceptualAE(nn.Module):
    def __init__(self, in_channels=3):
        super().__init__()
        self.encoder = Encoder(in_channels) #code for encoder network
        self.decoder = Decoder(in_channels) # code for decoder network
        self.perceptual = PerceptualLoss()# code for perceptual loss module

    def forward(self, x):
        z = self.encoder(x)# encode input to latent vector
        recon = self.decoder(z)# decode input to latent vector
        # align channels/spatial if necessary
        if recon.shape[1] != x.shape[1]:
            if recon.shape[1] == 1 and x.shape[1] == 3:
                recon = recon.repeat(1, 3, 1, 1) # code to expand grayscale to 3 channels
            elif recon.shape[1] == 3 and x.shape[1] == 1:
                recon = recon.mean(dim=1, keepdim=True) # Convert RGB to grayscale
        if recon.shape[2:] != x.shape[2:]:
            recon = F.interpolate(recon, size=x.shape[2:], mode='bilinear', align_corners=False)
        return recon # return reconstructed image

    def compute_loss(self, x, recon):
        if x.shape[1] == 1: # If input is 1-channel then convert both to RGB
            x = x.repeat(1, 3, 1, 1)
            recon = recon.repeat(1, 3, 1, 1)
        pixel = F.l1_loss(recon, x)# code for pixel reconstruction loss
        perc = self.perceptual(recon, x)# perceptual loss
        return pixel + 0.1 * perc # return the combine pixel loss + scaled perceptual loss
