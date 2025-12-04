# Models/ganomaly.py
# Import all libraries
import torch
import torch.nn as nn
import torch.nn.functional as F

class GANomaly(nn.Module):
    
    def __init__(self, in_channels=3, latent_dim=100):
        super().__init__()
        self.in_channels = in_channels
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(# Encoder
            nn.Conv2d(in_channels, 64, 4, 2, 1),# code to downsample spatial dims by 2
            nn.LeakyReLU(0.2, inplace=True),# leaky ReLU activation

            nn.Conv2d(64, 128, 4, 2, 1),# code to downsample spatial dims
            nn.BatchNorm2d(128),  # batch normalization for stable training
            nn.LeakyReLU(0.2, inplace=True),# leaky ReLU activation
        )

        # adaptive pooling by ensuring output has shape regardless of input size
        self.adaptive = nn.AdaptiveAvgPool2d((8, 8))
        flattened = 128 * 8 * 8 # number of features after flatten
        self.fc = nn.Linear(flattened, latent_dim)# code to map flattened features to latent space
        self.fc_decode = nn.Linear(latent_dim, flattened)

        self.decoder = nn.Sequential(# Decoder
            nn.ConvTranspose2d(128, 64, 4, 2, 1), # code to upsample
            nn.BatchNorm2d(64),# batch normalization
            nn.ReLU(inplace=True),# ReLU activation

            nn.ConvTranspose2d(64, in_channels, 4, 2, 1), # code to upsample
            nn.Sigmoid()
        )

    def forward(self, x):
        batch = x.size(0)  # code to get batch size
        h = self.encoder(x)# code to encode input 
        h_pool = self.adaptive(h)
        h_flat = h_pool.view(batch, -1)# code to flatten feature
        z = self.fc(h_flat)
        h_dec = self.fc_decode(z).view(batch, 128, 8, 8)
        recon = self.decoder(h_dec)  # reconstructed image

        # ensure channels match 
        if recon.shape[1] != x.shape[1]:
            if recon.shape[1] == 1 and x.shape[1] == 3:
                recon = recon.repeat(1, 3, 1, 1)# code to replicate channel
            elif recon.shape[1] == 3 and x.shape[1] == 1:
                recon = recon.mean(dim=1, keepdim=True)# code to reduce to 1 channel

        # ensure spatial size matches input
        if recon.shape[2:] != x.shape[2:]: # if spatial size mismatched then resize reconstruction to match input size
            recon = F.interpolate(recon, size=x.shape[2:], mode="bilinear", align_corners=False)

        return recon, z
# function to compute reconstruction loss
    def compute_loss(self, x, recon):
        return F.l1_loss(recon, x)
