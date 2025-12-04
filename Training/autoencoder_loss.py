# Training/autoencoder_loss.py
# import all the libraries needed 
import torch
import torch.nn as nn

class ReconstructionLoss(nn.Module):
    def __init__(self, reduction="mean"):   # Initialize parent nn.Module class
        super().__init__()   # here i am creating a Mean Squared Error loss instance.
        self.loss_fn = nn.MSELoss(reduction=reduction) # line of code where reduction is equal to "mean" that computes the mean loss across all pixels.

    def forward(self, input, target):
        if isinstance(input, (tuple, list)):# If the model output is a tuple then take only the reconstruction tensor
            input = input[0]
        if isinstance(target, (tuple, list)):# If the model output is a tuple then take only the reconstruction tensor
            input = input[0]
            target = target[0]
        return self.loss_fn(input, target)
