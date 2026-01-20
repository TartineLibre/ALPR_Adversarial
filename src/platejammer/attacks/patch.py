import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import numpy as np
from typing import List, Dict, Any, Tuple

from .base import AdversarialAttack, register_attack
from .gradient_proxy import GradientProxyAttack
from ..models.attention import GradCAM, get_target_layer

@register_attack
class PatchAttack(GradientProxyAttack):
    """
    Differentiable Patch Attack.
    Optimizes a set of geometric shapes (stickers) to evade ALPR.
    This creates a much more professional and "physical" look than pixel noise.
    """
    
    def __init__(self, config=None, **kwargs):
        super().__init__(config, **kwargs)
        self.num_patches = getattr(config, 'patch_count', 4)
        self.base_patch_size = getattr(config, 'patch_size', 0.15)
        self.sharpness = 25.0 # Sharpness of the soft-mask edges
        
        # Initialize GradCAM for attention extraction
        self.gradcams = []
        for model in self.models:
            target_layer = get_target_layer(model)
            self.gradcams.append(GradCAM(model, target_layer))

    def _generate_patch_mask(self, centers, sizes, height, width):
        """Generate differentiable soft-rectangles."""
        B = centers.shape[0]
        N = centers.shape[1]
        
        # Create coordinate grid [0, 1]
        y = torch.linspace(0, 1, height, device=self.device)
        x = torch.linspace(0, 1, width, device=self.device)
        grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
        
        # Reshape for broadcasting: [1, 1, H, W]
        grid_y = grid_y.view(1, 1, height, width)
        grid_x = grid_x.view(1, 1, height, width)
        
        # Reshape parameters for broadcasting: [B, N, 1, 1]
        c_y = centers[:, :, 0].view(B, N, 1, 1)
        c_x = centers[:, :, 1].view(B, N, 1, 1)
        s_y = sizes[:, :, 0].view(B, N, 1, 1)
        s_x = sizes[:, :, 1].view(B, N, 1, 1)
        
        # Calculate normalized distance from center (0 = center, 1 = edge)
        dist_y = torch.abs(grid_y - c_y) / (s_y / 2.0 + 1e-6)
        dist_x = torch.abs(grid_x - c_x) / (s_x / 2.0 + 1e-6)
        
        # Sigmoid-based soft rectangle
        mask_y = torch.sigmoid(self.sharpness * (1.0 - dist_y))
        mask_x = torch.sigmoid(self.sharpness * (1.0 - dist_x))
        
        return mask_y * mask_x # [B, N, H, W]

    def _generate_circle_mask(self, centers, sizes, height, width):
        """Generate differentiable soft-circles."""
        B = centers.shape[0]
        N = centers.shape[1]
        
        y = torch.linspace(0, 1, height, device=self.device)
        x = torch.linspace(0, 1, width, device=self.device)
        grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
        
        # Broadcasting
        grid_y = grid_y.view(1, 1, height, width)
        grid_x = grid_x.view(1, 1, height, width)
        
        c_y = centers[:, :, 0].view(B, N, 1, 1)
        c_x = centers[:, :, 1].view(B, N, 1, 1)
        s_y = sizes[:, :, 0].view(B, N, 1, 1)
        s_x = sizes[:, :, 1].view(B, N, 1, 1)
        
        # Elliptical distance metric
        dist_sq = ((grid_y - c_y) / (s_y / 2.0 + 1e-6))**2 + ((grid_x - c_x) / (s_x / 2.0 + 1e-6))**2
        dist = torch.sqrt(dist_sq + 1e-6)
        
        # Soft circle: 1 when dist < 1, 0 when dist > 1
        return torch.sigmoid(self.sharpness * (1.0 - dist))

    def _get_gaussian_kernel(self, kernel_size=5, sigma=1.0):
        """Generate a Gaussian kernel for gradient smoothing (TI-FGSM)."""
        # Create 1D Gaussian
        coords = torch.arange(kernel_size, dtype=torch.float32, device=self.device)
        coords -= kernel_size // 2
        
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g /= g.sum()
        
        # Create 2D kernel via outer product
        kernel = g[:, None] * g[None, :]
        kernel /= kernel.sum()
        
        # Reshape for conv2d: [1, 1, K, K]
        return kernel.view(1, 1, kernel_size, kernel_size)

    def _transform_gradients_ti(self, tensor_with_grad, kernel):
        """Apply Translation-Invariant gradient transformation."""
        if tensor_with_grad.grad is None:
            return
        
        grad = tensor_with_grad.grad.data
        
        # Apply Gaussian convolution to each channel
        # grad shape: [B, C, H, W]
        B, C, H, W = grad.shape
        
        # Convolve each channel separately
        smoothed_grad = torch.zeros_like(grad)
        padding = kernel.shape[-1] // 2
        
        for b in range(B):
            for c in range(C):
                # Add batch and channel dims for conv2d
                g = grad[b:b+1, c:c+1, :, :]
                smoothed = F.conv2d(g, kernel, padding=padding)
                smoothed_grad[b, c, :, :] = smoothed[0, 0, :, :]
        
        # Replace gradient
        tensor_with_grad.grad.data = smoothed_grad

    def _pgd_attack(self, img_tensor: torch.Tensor) -> torch.Tensor:
        """Optimize patch parameters (pos, size, color, alpha) for stealth."""
        batch_size, _, H, W = img_tensor.shape
        
        # 1. Initialize Patch Parameters
        # Centers [B, N, 2] in [0, 1]
        centers = torch.rand((batch_size, self.num_patches, 2), device=self.device, requires_grad=True)
        # Sizes [B, N, 2] - Initialize small (~5% of plate)
        sizes = torch.full((batch_size, self.num_patches, 2), 0.05, device=self.device, requires_grad=True)
        # Colors [B, N, 3] - Initialize dark (near 0.1)
        colors = (torch.rand((batch_size, self.num_patches, 3), device=self.device) * 0.2).detach().requires_grad_(True)
        # Alphas [B, N, 1] - Initialize semi-transparent (~40% for new constraint)
        alphas = (torch.rand((batch_size, self.num_patches, 1), device=self.device) * 0.3 + 0.2).detach().requires_grad_(True)
        
        # Texture Noise [B, 3, H, W] - Initialize to zero
        # Invisible adversarial noise bounded by epsilon
        delta = torch.zeros((batch_size, 3, H, W), device=self.device, requires_grad=True)
        
        # Optimize all parameters including noise
        optimizer = torch.optim.Adam([centers, sizes, colors, alphas, delta], lr=0.03)
        
        # Get clean state targets for ensemble
        with torch.no_grad():
            normalized_img = self._normalize(img_tensor)
            targets_list = []
            clean_features_list = []
            for model in self.models:
                logits = model(normalized_img)
                targets_list.append(torch.argmax(logits, dim=2))
                clean_features_list.append(model.features(normalized_img).detach())

        # Optimization Loop
        for step in range(self.steps):
            optimizer.zero_grad()
            
            # Constrain parameters for Stealth
            c = torch.sigmoid(centers)
            # Size: 2% to 12% of plate (very small)
            s = torch.clamp(torch.sigmoid(sizes), 0.02, 0.12)
            # Color: 0.0 to 0.35 (Dark shades)
            col = torch.clamp(torch.sigmoid(colors), 0.0, 0.35)
            # Alpha: 0.2 to 0.50 (Reduced max opacity to 50%!)
            a = torch.clamp(torch.sigmoid(alphas), 0.2, 0.50)
            
            # Noise Constraint: Epsilon = 0.02 (approx 5/255) - Invisible
            d = torch.clamp(delta, -0.02, 0.02)
            
            # Generate Masks [B, N, H, W]
            # Mix: First half Rectangles, Second half Circles
            n_rect = self.num_patches // 2
            n_circ = self.num_patches - n_rect
            
            mask_rect = self._generate_patch_mask(c[:, :n_rect], s[:, :n_rect], H, W)
            mask_circ = self._generate_circle_mask(c[:, n_rect:], s[:, n_rect:], H, W)
            
            patch_masks = torch.cat([mask_rect, mask_circ], dim=1)
            
            # Apply Alpha to Masks
            # [B, N, 1, 1] expansion for broadcasting
            alpha_expanded = a.view(batch_size, self.num_patches, 1, 1)
            weighted_masks = patch_masks.unsqueeze(1) * alpha_expanded # Error in dim? patch_masks is [B, N, H, W]
            weighted_masks = patch_masks * alpha_expanded # Correct: [B, N, H, W] * [B, N, 1, 1]
            
            # Composite Alpha
            # total_alpha: [B, 1, H, W]
            total_alpha = torch.sum(weighted_masks, dim=1, keepdim=True)
            total_alpha = torch.clamp(total_alpha, 0, 1) # Saturate at 1.0 (opaque)
            
            # Composite Color
            # [B, 3, H, W]
            color_accumulator = torch.sum(weighted_masks.unsqueeze(2) * col.view(batch_size, self.num_patches, 3, 1, 1), dim=1)
            weights_sum = torch.sum(weighted_masks, dim=1, keepdim=True) + 1e-6
            avg_color = color_accumulator / weights_sum
            
            # Add Invisible Noise into the patch color
            noisy_color = avg_color + d
            
            # Alpha Blend
            adv_img = img_tensor * (1.0 - total_alpha) + noisy_color * total_alpha
            
            # Apply EoT if enabled
            if self.eot_enabled:
                adv_img = self._apply_eot(adv_img)
                
            adv_input = self._normalize(adv_img)
            
            # Aggregate loss from all models with attention weighting
            total_loss = 0
            for i, model in enumerate(self.models):
                logits = model(adv_input)
                features = model.features(adv_input)
                
                # Extract attention map using GradCAM
                attention_map = self.gradcams[i].generate_cam(adv_input)  # [B, H, W]
                
                # Upsample attention map to noise resolution if needed
                if attention_map.shape[-2:] != d.shape[-2:]:
                    attention_map = F.interpolate(
                        attention_map.unsqueeze(1),
                        size=d.shape[-2:],
                        mode='bilinear',
                        align_corners=False
                    ).squeeze(1)
                
                # Loss A: Attention-Weighted Recognition Confusion
                # Focus on regions where the model pays attention (character areas)
                recog_loss = 0
                for j in range(targets_list[i].shape[1]):
                    ce_loss = F.cross_entropy(logits[:, j, :], targets_list[i][:, j], reduction='none')
                    # Weight by attention - higher loss in high-attention regions
                    weighted_ce = ce_loss * attention_map.mean(dim=(-2, -1))  # Average attention per image
                    recog_loss += weighted_ce.mean()
                
                # Loss B: Detection Evasion
                det_loss = F.mse_loss(features, clean_features_list[i])
                
                # Loss C: L2 Distance (Maximize)
                l2_dist_loss = torch.sqrt(torch.sum((features - clean_features_list[i])**2))
                
                # Recognition loss boosted by 5.0x and weighted by attention
                total_loss += (5.0 * recog_loss + self.det_weight * det_loss + self.l2_weight * l2_dist_loss)
            
            # Division by ensemble size
            total_loss = total_loss / len(self.models)
            
            # Optimization Goal: MINIMIZE negative loss (MAXIMIZE confusion)
            # Add penalty for large sizes or high opacity to encourage minimalism
            stealth_penalty = torch.mean(s) * 0.5 + torch.mean(a) * 0.2
            loss = -total_loss + stealth_penalty
            
            loss.backward()
            optimizer.step()
            
            if self.config.verbose and step % 10 == 0:
                print(f"    Step {step}/{self.steps} - Total Loss: {total_loss.item():.4f}")

        # Return final detatched result
        with torch.no_grad():
            c = torch.sigmoid(centers)
            s = torch.clamp(torch.sigmoid(sizes), 0.02, 0.12)
            col = torch.clamp(torch.sigmoid(colors), 0.0, 0.35)
            # Constraint: Max opacity 0.50
            a = torch.clamp(torch.sigmoid(alphas), 0.2, 0.50)
            d = torch.clamp(delta, -0.02, 0.02)
            
            n_rect = self.num_patches // 2
            
            mr = self._generate_patch_mask(c[:, :n_rect], s[:, :n_rect], H, W)
            mc = self._generate_circle_mask(c[:, n_rect:], s[:, n_rect:], H, W)
            pm = torch.cat([mr, mc], dim=1)
            
            wm = pm * a.view(batch_size, self.num_patches, 1, 1)
            
            ta = torch.clamp(torch.sum(wm, dim=1, keepdim=True), 0, 1)
            ca = torch.sum(wm.unsqueeze(2) * col.view(batch_size, self.num_patches, 3, 1, 1), dim=1)
            ws = torch.sum(wm, dim=1, keepdim=True) + 1e-6
            ac = ca / ws
            
            # Apply noise to patch color
            nc = ac + d
            
            final_adv = img_tensor * (1.0 - ta) + nc * ta
            return torch.clamp(final_adv, 0, 1).detach()
