import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import numpy as np
import random
from typing import Dict, Any, List, Optional
import torchvision.transforms as T

from .base import AdversarialAttack, register_attack
from ..models.surrogate import SurrogateALPR
from ..utils.dataset import get_transforms

@register_attack
class GradientProxyAttack(AdversarialAttack):
    """
    Advanced White-Box attack using an Ensemble of Surrogate Models.
    Features:
    - Multi-model ensemble (ResNet18, ResNet50, etc.) for transferability.
    - Expectation over Transformation (EoT) for physical robustness.
    - Hybrid Loss + L2 Feature Distance Maximization.
    - Adaptive Epsilon and TV Regularization.
    """
    
    def __init__(self, config=None, **kwargs):
        super().__init__(**kwargs)
        if config is None:
            config = kwargs.get('config')
            
        if config is None:
            raise ValueError("GradientProxyAttack requires a config object")
            
        self.config = config
        self.device = torch.device("cpu")
        
        # Ensemble configuration
        # Default to a single model if not specified
        self.surrogate_configs = getattr(config, 'surrogates', [
            {"path": "models/surrogate_best.pt", "backbone": "resnet18"}
        ])
        
        self.models = []
        self._load_ensemble()
        
        # Attack hyperparameters
        self.epsilon = config.perturbation_strength
        self.alpha = 2.0 / 255.0
        self.steps = getattr(config, 'max_iterations', 30)
        
        # Upgrade weights
        self.tv_weight = getattr(config, 'tv_weight', 0.05)
        self.det_weight = getattr(config, 'det_weight', 2.0)
        self.l2_weight = getattr(config, 'l2_weight', 1.0)
        self.eot_enabled = getattr(config, 'eot_enabled', True)
        self.adaptive_epsilon = getattr(config, 'adaptive_epsilon', True)

    def _load_ensemble(self):
        """Loads all surrogate models in the ensemble."""
        for cfg in self.surrogate_configs:
            model_path = cfg["path"]
            backbone = cfg.get("backbone", "resnet18")
            
            model = SurrogateALPR(max_len=10, backbone=backbone).to(self.device)
            try:
                state_dict = torch.load(model_path, map_location=self.device)
                model.load_state_dict(state_dict)
                model.eval()
                self.models.append(model)
                if self.config.verbose:
                    print(f"✓ Loaded {backbone} surrogate from {model_path}")
            except Exception as e:
                print(f"Warning: Could not load surrogate {model_path}: {e}")

        if not self.models:
            raise RuntimeError("No surrogate models loaded for ensemble attack.")

    def generate_perturbation(
        self,
        image: Image.Image,
        plate_region: tuple[int, int, int, int] | None = None,
        alpr_evaluator=None
    ) -> Image.Image:
        x, y, w, h = plate_region if plate_region else (0, 0, image.width, image.height)
        plate_crop = image.crop((x, y, x+w, y+h))
        img_tensor = T.ToTensor()(plate_crop).unsqueeze(0).to(self.device)
        
        perturbed_tensor = self._pgd_attack(img_tensor)
        
        perturbed_img_pil = T.ToPILImage()(perturbed_tensor.squeeze(0).cpu())
        output_image = image.copy()
        output_image.paste(perturbed_img_pil, (x, y))
        
        return output_image
        
    def _compute_sensitivity_mask(self, img: torch.Tensor) -> torch.Tensor:
        """Compute sensitivity mask for adaptive epsilon."""
        gray = 0.299 * img[:, 0] + 0.587 * img[:, 1] + 0.114 * img[:, 2]
        gray = gray.unsqueeze(1)
        dx = torch.abs(gray[:, :, :, :-1] - gray[:, :, :, 1:])
        dy = torch.abs(gray[:, :, :-1, :] - gray[:, :, 1:, :])
        dx = F.pad(dx, (0, 1))
        dy = F.pad(dy, (0, 0, 0, 1))
        mask = torch.clamp(dx + dy, 0, 1)
        mask = F.avg_pool2d(mask, kernel_size=3, stride=1, padding=1)
        return mask

    def _pgd_attack(self, img_tensor: torch.Tensor) -> torch.Tensor:
        """Ensemble PGD with EoT, Hybrid Loss, and Adaptive Epsilon."""
        with torch.no_grad():
            normalized_img = self._normalize(img_tensor)
            
            # Store clean states for each model
            targets_list = []
            clean_features_list = []
            for model in self.models:
                logits = model(normalized_img)
                targets_list.append(torch.argmax(logits, dim=2))
                clean_features_list.append(model.features(normalized_img).detach())
            
            # Sensitivity mask
            if self.adaptive_epsilon:
                sent_mask = self._compute_sensitivity_mask(img_tensor)
                epsilon_map = self.epsilon * (0.8 + 1.2 * sent_mask)
            else:
                epsilon_map = torch.full_like(img_tensor, self.epsilon)
            
        delta = torch.zeros_like(img_tensor).uniform_(-self.epsilon, self.epsilon)
        delta.data = torch.max(torch.min(delta, epsilon_map), -epsilon_map)
        delta.data = torch.clamp(img_tensor + delta, 0, 1) - img_tensor
        delta.requires_grad = True
        
        for _ in range(self.steps):
            adv_img = torch.clamp(img_tensor + delta, 0, 1)
            if self.eot_enabled:
                adv_img = self._apply_eot(adv_img)
            adv_input = self._normalize(adv_img)
            
            # Aggregate loss from all models
            total_loss = 0
            for i, model in enumerate(self.models):
                logits = model(adv_input)
                features = model.features(adv_input)
                
                # Loss A: Recognition Confusion
                recog_loss = 0
                for j in range(targets_list[i].shape[1]):
                    recog_loss += F.cross_entropy(logits[:, j, :], targets_list[i][:, j])
                
                # Loss B: Detection Evasion
                det_loss = F.mse_loss(features, clean_features_list[i])
                
                # Loss C: L2 Distance
                l2_dist_loss = torch.sqrt(torch.sum((features - clean_features_list[i])**2))
                
                total_loss += (recog_loss + self.det_weight * det_loss + self.l2_weight * l2_dist_loss)
            
            # Divide by ensemble size
            total_loss = total_loss / len(self.models)
            
            # Loss D: Total Variation (Minimize Smoothness penalty) - independent of model
            tv_loss = -self._tv_loss(delta)
            total_loss += self.tv_weight * tv_loss
            
            total_loss.backward()
            
            grad = delta.grad.detach()
            delta.data = delta + self.alpha * torch.sign(grad)
            delta.data = torch.max(torch.min(delta, epsilon_map), -epsilon_map)
            delta.data = torch.clamp(img_tensor + delta, 0, 1) - img_tensor
            delta.grad.zero_()
            
        return torch.clamp(img_tensor + delta, 0, 1).detach()

    def _apply_eot(self, img: torch.Tensor) -> torch.Tensor:
        angle = random.uniform(-5, 5)
        brightness = random.uniform(0.9, 1.1)
        transformed = T.functional.rotate(img, angle)
        transformed = transformed * brightness
        return torch.clamp(transformed, 0, 1)

    def _tv_loss(self, delta: torch.Tensor) -> torch.Tensor:
        return torch.sum(torch.abs(delta[:, :, :, :-1] - delta[:, :, :, 1:])) + \
               torch.sum(torch.abs(delta[:, :, :-1, :] - delta[:, :, 1:, :]))

    def _normalize(self, t: torch.Tensor) -> torch.Tensor:
        return T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(t)
