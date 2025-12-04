# Training/trainer.py
#import all libraries
import torch
import torch.nn as nn
from tqdm import tqdm
from torchvision.utils import save_image
import os

class Trainer:
    def __init__(self, model, dataloader, device="cpu", model_type="cae", output_dir="outputs", lr=1e-3, max_batches=None):
        self.model = model  #code to store the model object
        self.dataloader = dataloader #code to store the dataloader
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")  # Use GPU if available, else CPU
        self.model_type = model_type.lower()#code to store the model type
        self.output_dir = os.path.join(output_dir, model_type)# Code to create output folder
        os.makedirs(self.output_dir, exist_ok=True)
        self.max_batches = max_batches

        self.model.to(self.device) # Move model to device
        if self.model_type in ["cae", "vae", "perceptual", "ganomaly", "hybrid"]:
            self.criterion = nn.MSELoss(reduction='mean')# here i am using MSE reconstruction loss
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr) # here i am using adam optimizer
        else:
            self.criterion = None
            self.optimizer = None

    def _filter_normal_batch(self, imgs, labels):
        # Keep only normal samples whose label equals 0 
        try:
            labels = labels.cpu().numpy()  # Code to convert labels to numpy array
            normal_mask = (labels == 0)#code for mask
            if normal_mask.sum() == 0: # if there is no normal sample 
                return None, None #then return none
            keep_idx = [i for i, v in enumerate(normal_mask) if v]
            imgs = imgs[keep_idx] # code to Filter only those normal images

            return imgs, keep_idx
        except Exception: # If something goes wrong, keep all images

            return imgs, list(range(imgs.size(0)))
# training function
    def train(self, epochs=10):
        if self.model_type in ["patchcore", "padim"]:
            print(f"{self.model_type} does not require gradient training.")
            return None

        self.model.train()# set model into training mode
        loss_history = []#save epoch loss values

        for epoch in range(epochs): #for loop to loop through epochs
            epoch_loss = 0.0
            num_batches = 0
            loop = tqdm(self.dataloader, desc=f"Epoch {epoch+1}/{epochs}")
            for batch_idx, batch in enumerate(loop):# for loop to loop through mini batches
                if self.max_batches is not None and batch_idx >= self.max_batches:# if max_batches is set then stop
                    break

                if isinstance(batch, (list, tuple)):
                    imgs = batch[0].to(self.device)
                    labels = batch[1] if len(batch) > 1 else None
                else:
                    imgs = batch.to(self.device)
                    labels = None

                # If labels are present then keep normal images for training
                if labels is not None:
                    filtered = self._filter_normal_batch(imgs, labels)
                    if filtered[0] is None: # if no normal image then skip
                        continue
                    imgs = filtered[0].to(self.device) # use only images filtered

                # code to handle channel mismatch if any
                try:
                    expected = None
                    if hasattr(self.model, "encoder") and hasattr(self.model.encoder[0], "in_channels"):
                        expected = self.model.encoder[0].in_channels
                    if expected and imgs.shape[1] != expected: # If expected channels is not equal to actual channels, repeat channels
                        imgs = imgs.repeat(1, expected, 1, 1)
                except Exception:# if something fails then skip
                    pass

                self.optimizer.zero_grad() # code to reset gradients
                out = self.model(imgs)# code for forward pass
                if isinstance(out, (tuple, list)):
                    recon = out[0]
                else:
                    recon = out

                loss = self.criterion(recon, imgs)# code to compute reconstruction
                loss.backward()# code for back propagation
                self.optimizer.step()# code to update weights

                epoch_loss += loss.item()#code to accumulate loss
                num_batches += 1

                if batch_idx % 200 == 0:
                    # Save a few sample reconstructions 
                    n_save = min(3, imgs.size(0))
                    for i in range(n_save):
                        save_image(imgs[i].detach().cpu(), os.path.join(self.output_dir, f"orig_epoch{epoch+1}_b{batch_idx}_i{i}.png"))
                        save_image(recon[i].detach().cpu(), os.path.join(self.output_dir, f"recon_epoch{epoch+1}_b{batch_idx}_i{i}.png"))

                loop.set_postfix(loss=loss.item())

            avg_loss = epoch_loss / max(1, num_batches)
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.6f}")#print progress statement
            loss_history.append(avg_loss)# code to save loss value

        # save model
        model_path = os.path.join(self.output_dir, f"{self.model_type}_model.pth")
        torch.save(self.model.state_dict(), model_path)
        print(f"Model saved at {model_path}")
        return loss_history
