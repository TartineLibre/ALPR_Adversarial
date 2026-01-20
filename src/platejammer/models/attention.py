import torch
import torch.nn as nn
import torch.nn.functional as F

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for attention extraction.
    Identifies which regions of the input the model focuses on.
    """
    def __init__(self, model, target_layer):
        """
        Args:
            model: The surrogate model
            target_layer: The layer to extract gradients from (e.g., last conv layer)
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)
    
    def _save_activation(self, module, input, output):
        """Hook to save forward activations."""
        self.activations = output.detach()
    
    def _save_gradient(self, module, grad_input, grad_output):
        """Hook to save backward gradients."""
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_tensor, target_class=None):
        """
        Generate GradCAM attention map.
        
        Args:
            input_tensor: Input image [B, C, H, W]
            target_class: Target class index (if None, uses predicted class)
        
        Returns:
            cam: Attention map [B, H, W] normalized to [0, 1]
        """
        # Forward pass
        self.model.zero_grad()
        output = self.model(input_tensor)
        
        # For multi-head output (multiple character positions)
        # Take mean across all positions or focus on specific position
        if target_class is None:
            # Use the average logit across all positions
            score = output.mean()
        else:
            score = output[:, target_class, :].mean()
        
        # Backward pass
        score.backward(retain_graph=True)
        
        # Get gradients and activations
        gradients = self.gradients  # [B, C, H', W']
        activations = self.activations  # [B, C, H', W']
        
        # Global average pooling of gradients
        weights = F.adaptive_avg_pool2d(gradients, 1)  # [B, C, 1, 1]
        
        # Weighted combination of activations
        cam = torch.sum(weights * activations, dim=1, keepdim=False)  # [B, H', W']
        
        # ReLU to keep only positive contributions
        cam = F.relu(cam)
        
        # Normalize to [0, 1]
        cam_min = cam.view(cam.size(0), -1).min(dim=1, keepdim=True)[0].view(-1, 1, 1)
        cam_max = cam.view(cam.size(0), -1).max(dim=1, keepdim=True)[0].view(-1, 1, 1)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        
        # Upsample to input size
        cam = F.interpolate(
            cam.unsqueeze(1), 
            size=input_tensor.shape[2:], 
            mode='bilinear', 
            align_corners=False
        ).squeeze(1)
        
        return cam

def get_target_layer(model):
    """Get the appropriate target layer for GradCAM based on backbone."""
    if model.backbone_name in ["resnet18", "resnet50"]:
        # Last convolutional layer in ResNet
        return model.features[-2][-1]  # Layer4's last block
    elif model.backbone_name == "vgg16":
        # Last conv layer in VGG
        return model.features[-1]
    else:
        raise ValueError(f"Unsupported backbone: {model.backbone_name}")
