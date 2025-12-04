# Models/vae.py
#import libraries
import torch
import torch.nn as nn
import torch.nn.functional as F

class VAE(nn.Module):
    def __init__(self, in_channels=3, latent_dim=128):
        super().__init__()
        self.in_channels = in_channels  # Number of input channels
        self.latent_dim = latent_dim # Size of the latent vector z

        # encoder to reduces spatial by factor 4 
        self.encoder = nn.Sequential(# First conv layer 
            nn.Conv2d(in_channels, 32, 3, padding=1),#code to keep spatial size same with padding
            nn.ReLU(inplace=True),# Activation
            nn.MaxPool2d(2), # Downscale by 2

            nn.Conv2d(32, 64, 3, padding=1),# Second conv 
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2), # Downscale again
        )

        # adaptive pooling so flattened so is consistent for the typical image sizes
        self.adaptive = nn.AdaptiveAvgPool2d((8, 8))
        flattened = 64 * 8 * 8 # Number of features after flattening

        self.fc_mu = nn.Linear(flattened, latent_dim)
        self.fc_logvar = nn.Linear(flattened, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, flattened)
  # DECODER
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (64, 8, 8)),
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2), # Upsample
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, in_channels, kernel_size=2, stride=2), # Upsample
            nn.Sigmoid()
        )
   # ENCODER FORWARD PASS
    def encode(self, x):
        h = self.encoder(x)# code to pass through convolution layers
        h = self.adaptive(h)
        h = h.view(h.size(0), -1) # code to flatten features into vector
        return self.fc_mu(h), self.fc_logvar(h)
  # Reparameterization
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)# Code to cnvert log variance to standard deviation
        eps = torch.randn_like(std)# Sample ε
        return mu + eps * std  # Reparameterization
 # DECODER FORWARD PASS
    def decode(self, z, target_size=None):
        h = self.fc_decode(z)  # code to map latent vector to decoder input
        recon = self.decoder(h) # Transposed convolution
        if target_size is not None and recon.shape[2:] != target_size:
            recon = F.interpolate(recon, size=target_size, mode="bilinear", align_corners=False)
        return recon
# FUNCTION FOR FULL FORWARD PASS
    def forward(self, x):
        mu, logvar = self.encode(x)#code to produce latent distribution parameters
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, target_size=x.shape[2:]) # code to reconstruct image
        return recon, mu, logvar  # Return reconstruction + latent stats
# CODE TO COMPUTE VAE LOSS FUNCTION
    def compute_loss(self, x, recon, mu, logvar):
        recon_loss = F.l1_loss(recon, x)
        kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + 0.01 * kld# return Final loss = recon + scaled KL term
