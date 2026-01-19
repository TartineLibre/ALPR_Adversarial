import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import numpy as np
from typing import Dict, Any, List, Optional
import torchvision.transforms as T

from .base import AdversarialAttack, register_attack
from ..models.surrogate import SurrogateALPR
from ..utils.dataset import get_transforms

@register_attack
class GradientProxyAttack(AdversarialAttack):
    """
    White-Box attack using a Surrogate Model to generate adversarial examples.
    Transferability relies on the surrogate learning similar features to the target ALPR.
    """
    
    def __init__(self, config=None, **kwargs):
        super().__init__(**kwargs)
        if config is None:
            # Try to get from kwargs if passed as keyword
            config = kwargs.get('config')
            
        if config is None:
            raise ValueError("GradientProxyAttack requires a config object")
            
        self.config = config
        self.device = torch.device("cpu")  # Force CPU to avoid CUDA conflict with ALPR SDK
        
        # Load Surrogate Model
        self.model = SurrogateALPR(max_len=10).to(self.device)
        self._load_model()
        self.model.eval()
        
        # Attack hyperparameters
        self.epsilon = config.perturbation_strength # Magnitude of perturbation
        self.alpha = 2.0 / 255.0 # Step size
        self.steps = config.max_iterations # Iterations for PGD
        
        self.transforms = get_transforms()

    def _load_model(self):
        """Loads trained surrogate weights."""
        model_path = getattr(self.config, 'surrogate_path', 'models/surrogate_best.pt')
        try:
            # Try to load relative to src/platejammer first, then absolute
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            if self.config.verbose:
                print(f"✓ Loaded surrogate model from {model_path}")
        except Exception as e:
            print(f"Warning: Could not load surrogate model: {e}")
            print("Gradient attacks will fail until model is trained.")

    def generate_perturbation(
        self,
        image: Image.Image,
        plate_region: tuple[int, int, int, int] | None = None,
        alpr_evaluator=None
    ) -> Image.Image:
        """
        Generates adversarial example using PGD on the surrogate model.
        """
        x, y, w, h = plate_region if plate_region else (0, 0, image.width, image.height)
        
        # 1. Prepare Input
        # We attack only the plate region
        plate_crop = image.crop((x, y, x+w, y+h))
        
        # Convert to tensor [1, 3, H, W]
        # Note: We must be careful about transforms. 
        # The model expects normalized tensors, but we need to optimize in 0-1 space usually
        # Or we optimize in normalized space and revert.
        # Let's optimize in basic tensor space [0,1] and normalize before forward pass.
        
        img_tensor = T.ToTensor()(plate_crop).unsqueeze(0).to(self.device)
        
        # 2. PGD Attack
        perturbed_tensor = self._pgd_attack(img_tensor)
        
        # 3. Construct Output
        # Convert back to PIL
        perturbed_img_pil = T.ToPILImage()(perturbed_tensor.squeeze(0).cpu())
        
        # Paste back into original image
        output_image = image.copy()
        output_image.paste(perturbed_img_pil, (x, y))
        
        return output_image
        
    def _pgd_attack(self, img_tensor: torch.Tensor) -> torch.Tensor:
        """
        Projected Gradient Descent (PGD) / Madry's Attack
        """
        # Get model prediction for original image as ground truth (Untargeted Attack)
        # We want to maximize loss away from the original prediction
        # Or maximize loss away from the GROUND TRUTH if we knew it?
        # We don't necessarily know the ground truth label here unless passed.
        # But we can assume the model's prediction on clean image is "correct" enough 
        # to drive away from. Or we just want to disrupt features.
        
        # Better: Maximize Entropy (Uncertainty) or Minimize Confidence of top-1
        
        with torch.no_grad():
            clean_logits = self.model(self._normalize(img_tensor))
            targets = torch.argmax(clean_logits, dim=2) # [1, 10]
            
        # Initialize perturbation (Random start)
        delta = torch.zeros_like(img_tensor).uniform_(-self.epsilon, self.epsilon)
        delta.data = torch.clamp(img_tensor + delta, 0, 1) - img_tensor
        delta.requires_grad = True
        
        for _ in range(self.steps):
            adv_input = self._normalize(torch.clamp(img_tensor + delta, 0, 1))
            
            logits = self.model(adv_input) # [1, 10, 37]
            
            # Loss: CrossEntropy against Original Prediction (Untargeted)
            # We want to MAXIMIZE this loss to move away from original prediction
            loss = 0
            for i in range(targets.shape[1]): # For each character
                loss += F.cross_entropy(logits[:, i, :], targets[:, i])
                
            loss.backward()
            
            # Update delta
            grad = delta.grad.detach()
            delta.data = torch.clamp(delta + self.alpha * torch.sign(grad), -self.epsilon, self.epsilon)
            delta.data = torch.clamp(img_tensor + delta, 0, 1) - img_tensor
            delta.grad.zero_()
            
        return torch.clamp(img_tensor + delta, 0, 1).detach()

    def _normalize(self, t: torch.Tensor) -> torch.Tensor:
        """Apply ImageNet normalization."""
        return T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(t)
