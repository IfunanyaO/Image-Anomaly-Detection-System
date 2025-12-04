# hybrid_autoencoder.py
# import libraries
import torch
import torch.nn as nn
import torch.nn.functional as F
#hybridautoencoder
class HybridAutoencoder(nn.Module):
    def __init__(self, input_channels=3, latent_dim=64):
        super().__init__()

        self.encoder = nn.Sequential(#encoder
            nn.Conv2d(input_channels, 32, 3, stride=2, padding=1),#code to upsample feature maps
            nn.ReLU(),# non linearity activation

            nn.Conv2d(32, 64, 3, stride=2, padding=1),#code to upsample feature maps
            nn.ReLU(),# non linearity activation

            nn.Conv2d(64, 128, 3, stride=2, padding=1),#code to upsample feature maps
            nn.ReLU(),# non linearity activation
        )

        self.adaptive = nn.AdaptiveAvgPool2d((4, 4))

        self.fc_mu = nn.Linear(128*4*4, latent_dim)
        self.fc_logvar = nn.Linear(128*4*4, latent_dim)

        self.dec_fc = nn.Linear(latent_dim, 128*4*4)

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), #code to upsample feature maps
            nn.ReLU(),# non linearity activation

            nn.ConvTranspose2d(64, 32, 4, 2, 1),#code to upsample feature maps
            nn.ReLU(),# non linearity activation

            nn.ConvTranspose2d(32, input_channels, 4, 2, 1),#code to upsample feature maps
            nn.Sigmoid()
        )
#function for reparameterization
    def reparameterize(self, mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
# function for forward pass
    def forward(self, x):
        h = self.adaptive(self.encoder(x))# code for fixed size pooled features
        h = h.view(h.size(0), -1)# code use for flattening

        mu = self.fc_mu(h) # code for latent mean
        logvar = self.fc_logvar(h) # code for latent log-variance

        z = self.reparameterize(mu, logvar)

        out = self.dec_fc(z).view(-1, 128, 4, 4) # code to reshape to feature map
        out = self.decoder(out) # code to reconstruct image

        return out, mu, logvar
# function to compute loss
    def compute_loss(self, x, recon, mu, logvar):
        recon_loss = F.l1_loss(recon, x) # code for reconstruction loss
        kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp()) # code for KL divergence loss use for latent regularization
        return recon_loss + 0.01 * kld # return total loss which is recon + small weight * KL
