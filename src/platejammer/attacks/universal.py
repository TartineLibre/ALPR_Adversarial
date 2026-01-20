import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import numpy as np
import os
from typing import List, Dict, Any, Optional

from .base import AdversarialAttack, register_attack
from ..models.surrogate import SurrogateALPR
from .gradient_proxy import GradientProxyAttack

@register_attack
class UniversalAttack(GradientProxyAttack):
    """
    Universal Adversarial Perturbation (UAP) attack.
    Optimizes a single noise pattern that works across a dataset of license plates.
    """
    
    def __init__(self, config=None, **kwargs):
        super().__init__(config, **kwargs)
        self.uap_pattern = None
        self.uap_path = getattr(config, 'uap_path', 'models/uap_pattern.pt')
        self._load_uap()

    def _load_uap(self):
        """Load persistent UAP pattern if it exists."""
        if os.path.exists(self.uap_path):
            self.uap_pattern = torch.load(self.uap_path, map_location=self.device)
            if self.config.verbose:
                print(f"✓ Loaded Universal Perturbation pattern from {self.uap_path}")

    def generate_perturbation(
        self,
        image: Image.Image,
        plate_region: tuple[int, int, int, int] | None = None,
        alpr_evaluator=None
    ) -> Image.Image:
        """Apply the universal pattern to the plate region."""
        if self.uap_pattern is None:
            # Fallback to standard gradient proxy if no UAP is trained
            if self.config.verbose:
                print(" ! No UAP pattern found. Falling back to per-image optimization.")
            return super().generate_perturbation(image, plate_region, alpr_evaluator)

        x, y, w, h = plate_region if plate_region else (0, 0, image.width, image.height)
        plate_crop = image.crop((x, y, x+w, y+h))
        
        # Resize UAP to match plate size if needed
        # UAP is stored as a 1x3xH_base x W_base tensor, usually 128x256 or similar
        uap = F.interpolate(self.uap_pattern, size=(h, w), mode='bilinear', align_corners=False)
        
        img_tensor = T.ToTensor()(plate_crop).unsqueeze(0).to(self.device)
        
        # Apply UAP
        perturbed_tensor = torch.clamp(img_tensor + uap, 0, 1)
        
        perturbed_img_pil = T.ToPILImage()(perturbed_tensor.squeeze(0).cpu())
        output_image = image.copy()
        output_image.paste(perturbed_img_pil, (x, y))
        
        return output_image

    def train_uap(self, dataloader: torch.utils.data.DataLoader, epochs: int = 5):
        """
        Train the UAP pattern over a dataset.
        """
        print(f"🌀 Training Universal Adversarial Perturbation (Ensemble + Hybrid Loss)...")
        
        h_uap, w_uap = 128, 256
        delta = torch.zeros((1, 3, h_uap, w_uap), device=self.device, requires_grad=True)
        
        # Slower LR with Adam often works better for UAP stability
        optimizer = torch.optim.Adam([delta], lr=0.01) 
        
        for epoch in range(epochs):
            epoch_loss = 0
            for batch_idx, batch in enumerate(dataloader):
                images = batch["image"].to(self.device) 
                labels = batch["label"].to(self.device)
                
                optimizer.zero_grad()
                
                curr_delta = F.interpolate(delta, size=images.shape[2:], mode='bilinear', align_corners=False)
                adv_images = torch.clamp(images + curr_delta, 0, 1)
                
                # Apply random EoT to each image in batch for robustness
                if self.eot_enabled:
                    adv_images = self._apply_eot(adv_images)
                
                normalized_adv = self._normalize(adv_images)
                
                total_adv_loss = 0
                for i, model in enumerate(self.models):
                    logits = model(normalized_adv)
                    features = model.features(normalized_adv)
                    
                    with torch.no_grad():
                        clean_features = model.features(self._normalize(images)).detach()
                    
                    # 1. Recognition Confusion (Maximize CrossEntropy)
                    recog_loss = 0
                    for j in range(labels.shape[1]):
                        recog_loss += F.cross_entropy(logits[:, j, :], labels[:, j])
                    
                    # 2. Detection Evasion (Maximize Feature Distance)
                    # We use higher weights here for UAP because it's a "blunt" attack
                    det_loss = F.mse_loss(features, clean_features)
                    l2_dist_loss = torch.sqrt(torch.sum((features - clean_features)**2))
                    
                    total_adv_loss += (recog_loss + self.det_weight * 5 * det_loss + self.l2_weight * 5 * l2_dist_loss)
                
                # We want to MAXIMIZE total_adv_loss, so we minimize -total_adv_loss
                adv_loss_term = - (total_adv_loss / (len(self.models) * images.shape[0]))
                
                # Smoothness penalty (MINIMIZE this)
                tv_loss = self._tv_loss(delta)
                
                # Total loss to MINIMIZE
                loss = adv_loss_term + self.tv_weight * tv_loss
                
                loss.backward()
                optimizer.step()
                
                # Clamp delta to epsilon budget
                with torch.no_grad():
                    delta.data = torch.clamp(delta.data, -self.epsilon, self.epsilon)
                
                epoch_loss += loss.item()
                
                if batch_idx % 10 == 0:
                    print(f"  Epoch [{epoch+1}/{epochs}] Batch [{batch_idx}/{len(dataloader)}] Loss: {loss.item():.4f}")
            
            print(f"✅ Epoch {epoch+1} Complete. Avg Loss: {epoch_loss/len(dataloader):.4f}")

        self.uap_pattern = delta.detach()
        torch.save(self.uap_pattern, self.uap_path)
        print(f"💾 Universal Perturbation saved to {self.uap_path}")
