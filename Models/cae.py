# Models/cae.py
#import libraries
import torch
import torch.nn as nn
import torch.nn.functional as F

class CAE(nn.Module):
    def __init__(self, in_channels: int = 3, latent_channels: int = 64):
        super().__init__()
        self.in_channels = in_channels# code to save number of input channels 
        self.encoder = nn.Sequential(      # ENCODER
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True), # non linear activation
            nn.MaxPool2d(2),# downsample by 2

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),# downsample by 2
        )
#decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),#code to upsample feature maps
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, in_channels, kernel_size=2, stride=2),# code to upsample feature maps again
            nn.Sigmoid()#sigmoid activation
        )
# function for forward pass
    def forward(self, x: torch.Tensor):
        orig_size = x.shape[2:], x.shape[3:] if x.dim() >= 4 else None # line of code is use to save original spatial size 
        z = self.encoder(x) # code to encode image into latent tensor z
        recon = self.decoder(z) # code to decode latent representation back to image

        # If channels mismatch 
        if recon.shape[1] != x.shape[1]:
            if recon.shape[1] == 1 and x.shape[1] == 3:
                recon = recon.repeat(1, 3, 1, 1) # code to duplicate channel 3 times
            elif recon.shape[1] == 3 and x.shape[1] == 1:# if the decoder output 3 channels but the input is in greyscale
                recon = recon.mean(dim=1, keepdim=True)# then convert RGB to grayscale

        # code to ensure that spatial size matches input 
        if recon.shape[2:] != x.shape[2:]:
            recon = F.interpolate(recon, size=x.shape[2:], mode="bilinear", align_corners=False)

        return recon# return final reconstructed image

    def compute_loss(self, x: torch.Tensor, recon: torch.Tensor):
        # L1 loss is robust for reconstructions
        return F.l1_loss(recon, x)
