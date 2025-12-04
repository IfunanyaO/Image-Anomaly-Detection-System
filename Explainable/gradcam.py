# Explainable/gradcam.py
import torch #importing all the tools needed
import numpy as np
from PIL import Image
import torchvision.transforms.functional as TF

class GradCAM:
    def __init__(self, model):#init function
        self.model = model
        self.activations = None #code to store activations
        self.gradients = None # code to store gradients
        self._fwd_hook = None # code to handle for forward hook
        self._bwd_hook = None # code to handle for backward hook

    def register_hooks(self, target_layer):
        # function for forward hook and store activations 
        def _forward_hook(module, inp, output):
            try:
                self.activations = output.clone().detach()# code to clone and detach to avoid interfering with autograd
            except Exception:
                # fallback to detach if clone fails
                self.activations = output.detach()
        # function for backward hook and clone gradients
        def _backward_hook(module, grad_in, grad_out):
            try:
                # grad_out is a tuple so take first entry, clone and detach
                g = grad_out[0].clone().detach()
            except Exception:
                g = grad_out[0].detach()
            self.gradients = g
# code to register the hooks on the convolutional layer that was chosen
        self._fwd_hook = target_layer.register_forward_hook(_forward_hook)
        self._bwd_hook = target_layer.register_backward_hook(_backward_hook)
# function for remove hooks
    def remove_hooks(self):
        try:# code to remove any previously registered hooks safely and clear stored maps
            if self._fwd_hook is not None:
                self._fwd_hook.remove()
        except Exception:
            pass
        try:
            if self._bwd_hook is not None:
                self._bwd_hook.remove()
        except Exception:
            pass
        self._fwd_hook = None  #code for forward hook
        self._bwd_hook = None #code for backward hook
        self.activations = None #code for activations
        self.gradients = None #code for gradient

    def compute_cam(self, activations, gradients, out_size=None):
        # accept batch dimension
        if activations.dim() == 4:
            a = activations[0]
        else:
            a = activations
        if gradients.dim() == 4:
            g = gradients[0]
        else:
            g = gradients

        # code for global average pooling of gradients
        weights = g.mean(dim=(1,2), keepdim=True) 
        # code for the weighted sum of activations 
        cam = (weights * a).sum(dim=0).cpu().numpy() 
        # apply relu and normalize
        cam = np.maximum(cam, 0)
        if cam.max() > 0:
            cam = cam / (cam.max() + 1e-8)
        # resize to out size if provided
        if out_size is not None and cam.shape != (out_size[0], out_size[1]):
            import cv2
            cam = cv2.resize(cam, (out_size[1], out_size[0]))  # cv2: (w,h)
        return cam
#function for overlay heatmap
    def overlay_heatmap(self, tensor_img, cam, alpha=0.5):
        if tensor_img.dim() == 3:
            img = TF.to_pil_image(tensor_img.clamp(0,1))
        else:
            img = TF.to_pil_image(tensor_img.squeeze().clamp(0,1))
        # code to onvert cam to 3 channel heatmap
        heatmap = Image.fromarray(np.uint8(255 * cam)).resize(img.size).convert("L")
        # code to apply color map 
        hm = np.array(heatmap)
        # create a simple colored heatmap then stack channels
        cmap = np.stack([hm, np.clip(255 - hm,0,255), np.zeros_like(hm)], axis=2).astype(np.uint8)
        hm_img = Image.fromarray(cmap)
        overlay = Image.blend(img.convert("RGB"), hm_img.convert("RGB"), alpha=alpha) # code to blend heatmap with original image
        return overlay
# function to generate heatmap
    def generate_heatmap(self, tensor_img, target_layer=None):
        raise NotImplementedError("Use register_hooks + model forward/backward to capture activations/gradients, then compute_cam().")
