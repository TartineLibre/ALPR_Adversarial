"""Base classes for adversarial attacks."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple
import numpy as np
from PIL import Image


class AdversarialAttack(ABC):
    """Base class for all adversarial attacks on ALPR systems.
    
    All attack implementations should inherit from this class and implement
    the generate_perturbation method.
    """
    
    def __init__(self, **kwargs: Any):
        """Initialize attack with parameters.
        
        Args:
            **kwargs: Attack-specific parameters
        """
        self.params = kwargs
        self.name = self.__class__.__name__
    
    @abstractmethod
    def generate_perturbation(
        self,
        image: Image.Image,
        plate_region: Tuple[int, int, int, int] | None = None,
        alpr_evaluator: Any = None
    ) -> Image.Image:
        """Generate adversarial perturbation for the given image.
        
        Args:
            image: Input image (PIL Image)
            plate_region: Optional plate bounding box (x, y, w, h)
            alpr_evaluator: ALPR interface for black-box optimization
            
        Returns:
            Perturbed image
        """
        raise NotImplementedError
    
    def apply_printability_constraints(
        self,
        image: np.ndarray,
        smoothness_weight: float = 0.5
    ) -> np.ndarray:
        """Apply printability constraints to perturbation.
        
        Args:
            image: Image array (H, W, C)
            smoothness_weight: Weight for smoothness penalty
            
        Returns:
            Constrained image array
        """
        # Project to CMYK gamut (simplified - just clip for now)
        image = np.clip(image, 0, 255)
        
        # Apply smoothness (simple bilateral-style smoothing)
        if smoothness_weight > 0:
            from scipy.ndimage import gaussian_filter
            smoothed = gaussian_filter(image, sigma=smoothness_weight)
            image = (1 - smoothness_weight) * image + smoothness_weight * smoothed
        
        return image.astype(np.uint8)
    
    def calculate_perceptual_loss(
        self,
        original: Image.Image,
        perturbed: Image.Image
    ) -> Dict[str, float]:
        """Calculate perceptual quality metrics.
        
        Args:
            original: Original image
            perturbed: Perturbed image
            
        Returns:
            Dictionary of metrics (ssim, psnr, lpips)
        """
        from skimage.metrics import structural_similarity as ssim
        from skimage.metrics import peak_signal_noise_ratio as psnr
        import torch
        import torchvision.transforms as T
        
        orig_arr = np.array(original)
        pert_arr = np.array(perturbed)
        
        # Ensure same shape
        if orig_arr.shape != pert_arr.shape:
            pert_arr = np.array(perturbed.resize(original.size))
        
        # Calculate classical metrics
        ssim_val = ssim(orig_arr, pert_arr, channel_axis=2, data_range=255)
        psnr_val = psnr(orig_arr, pert_arr, data_range=255)
        
        results = {
            "ssim": float(ssim_val),
            "psnr": float(psnr_val)
        }
        
        # Calculate LPIPS if possible
        try:
            import lpips
            # Initialize model (lazy loading)
            if not hasattr(self, '_lpips_model'):
                self._lpips_model = lpips.LPIPS(net='vgg', verbose=False)
            
            # Prepare tensors [-1, 1]
            transform = T.Compose([
                T.ToTensor(),
                T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
            
            # Ensure images are in correct format for transform
            img1 = original.convert('RGB')
            img2 = perturbed.convert('RGB')
            if img1.size != img2.size:
                img2 = img2.resize(img1.size)
                
            t1 = transform(img1).unsqueeze(0)
            t2 = transform(img2).unsqueeze(0)
            
            with torch.no_grad():
                lpips_val = self._lpips_model(t1, t2).item()
            
            results["lpips"] = float(lpips_val)
        except Exception as e:
            # Fallback if lpips fails or is not installed
            pass
            
        return results
    
    def serialize(self) -> Dict[str, Any]:
        """Serialize attack configuration for metadata.
        
        Returns:
            Dictionary with attack type and parameters
        """
        return {
            "attack_type": self.name,
            "parameters": self.params
        }


# Registry for attack methods
ATTACK_REGISTRY: Dict[str, type[AdversarialAttack]] = {}


def register_attack(attack_class: type[AdversarialAttack]) -> type[AdversarialAttack]:
    """Decorator to register an attack method.
    
    Args:
        attack_class: Attack class to register
        
    Returns:
        The same attack class (decorator pattern)
    """
    name = attack_class.__name__.replace("Attack", "").lower()
    if name in ATTACK_REGISTRY:
        raise ValueError(f"Attack '{name}' already registered")
    ATTACK_REGISTRY[name] = attack_class
    return attack_class


def get_attack(name: str) -> type[AdversarialAttack]:
    """Get attack class by name.
    
    Args:
        name: Attack name
        
    Returns:
        Attack class
    """
    normalized_name = name.lower().replace("_", "")
    if normalized_name not in ATTACK_REGISTRY:
        raise ValueError(f"Unknown attack: {name} (normalized: {normalized_name}). Available: {list(ATTACK_REGISTRY.keys())}")
    return ATTACK_REGISTRY[normalized_name]
