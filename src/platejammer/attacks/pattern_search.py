"""Pattern search attack for ALPR evasion."""

import random
from typing import Any, Tuple
import numpy as np
from PIL import Image, ImageDraw

from .base import AdversarialAttack, register_attack


@register_attack
class PatternSearchAttack(AdversarialAttack):
    """Pattern-based black-box attack optimized for detection evasion.
    
    Uses strategic placement of shapes, textures, and noise to disrupt
    ALPR plate detection while maintaining visual quality.
    """
    
    def __init__(
        self,
        num_shapes: int = 20,
        shape_types: list[str] | None = None,
        min_size: int | float = 0.02,  # 2% of plate width
        max_size: int | float = 0.10,  # 10% of plate width
        opacity_range: Tuple[float, float] = (0.3, 0.7),
        iterations: int = 10,
        **kwargs: Any
    ):
        """Initialize pattern search attack.
        
        Args:
            num_shapes: Number of shapes to add per iteration
            shape_types: List of shape types ("rect", "ellipse", "line", "triangle")
            min_size: Minimum shape size (pixels if > 1, ratio of plate width if < 1)
            max_size: Maximum shape size (pixels if > 1, ratio of plate width if < 1)
            opacity_range: Range of opacity values (0-1)
            iterations: Number of refinement iterations
        """
        super().__init__(**kwargs)
        self.num_shapes = num_shapes
        self.shape_types = shape_types or ["rect", "ellipse", "line"]
        self.min_size = min_size
        self.max_size = max_size
        self.opacity_range = opacity_range
        self.iterations = iterations
    
    def generate_perturbation(
        self,
        image: Image.Image,
        plate_region: Tuple[int, int, int, int] | None = None,
        alpr_evaluator: Any = None
    ) -> Image.Image:
        """Generate pattern-based perturbation.
        
        Strategy: Iteratively add shapes to plate region and evaluate
        detection rate. Keep patterns that reduce detection.
        """
        if plate_region is None:
            # If no plate region provided, target center area
            w, h = image.size
            plate_region = (w // 4, h // 3, w // 2, h // 3)
        
        best_image = image.copy()
        best_score = 1.0  # Start with worst score (100% detection)
        
        for iteration in range(self.iterations):
            # Create candidate perturbation
            candidate = best_image.copy()
            candidate = self._add_pattern_layer(candidate, plate_region)
            
            # Evaluate with ALPR if available
            if alpr_evaluator is not None:
                result = alpr_evaluator.evaluate(candidate)
                detection_score = result.get("detection_confidence", 1.0)
                
                # Keep if better (lower detection)
                if detection_score < best_score:
                    best_image = candidate
                    best_score = detection_score
                    if self.params.get("verbose", False):
                        print(f"  Iteration {iteration+1}: detection={detection_score:.3f}")
            else:
                # No evaluator - just use the patterns
                best_image = candidate
        
        return best_image
    
    def _add_pattern_layer(
        self,
        image: Image.Image,
        region: Tuple[int, int, int, int]
    ) -> Image.Image:
        """Add a layer of shapes to the plate region.
        
        Args:
            image: Current image
            region: Target region (x, y, w, h)
            
        Returns:
            Image with added patterns
        """
        x, y, w, h = region
        
        # Calculate dynamic sizes based on plate width
        min_s = self.min_size
        max_s = self.max_size
        
        if isinstance(min_s, float) and min_s < 1.0:
            min_s = max(1, int(w * min_s))
        if isinstance(max_s, float) and max_s < 1.0:
            max_s = max(min_s + 1, int(w * max_s))
            
        # Ensure integer values
        min_s = int(min_s)
        max_s = int(max_s)
        
        # Clamp coordinates to ensure shapes are within region
        # Adjust max_s to fit entirely within the plate region if possible
        # Or let them overlap slightly but center must be inside
        
        # Create overlay for transparency
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        
        for _ in range(self.num_shapes):
            size = random.randint(min_s, max_s)
            
            # Random position within region - ensure shape stays largely inside
            # Allow shapes to touch edges but try to keep them centered on plate
            sx = random.randint(x, max(x, x + w - size))
            sy = random.randint(y, max(y, y + h - size))
            
            # Random color (dark colors work better for disruption)
            color_val = random.randint(0, 128)  # Darker colors
            opacity = int(255 * random.uniform(*self.opacity_range))
            color = (color_val, color_val, color_val, opacity)
            
            # Random shape
            shape_type = random.choice(self.shape_types)
            
            if shape_type == "rect":
                draw.rectangle(
                    (sx, sy, sx + size, sy + size),
                    fill=color
                )
            elif shape_type == "ellipse":
                draw.ellipse(
                    (sx, sy, sx + size, sy + size),
                    fill=color
                )
            elif shape_type == "line":
                # Thin horizontal/vertical lines
                # Scale thickness too
                thickness = max(1, int(size * 0.15))
                if random.random() < 0.5:
                    # Horizontal line
                    draw.rectangle(
                        (sx, sy, sx + size, sy + thickness),
                        fill=color
                    )
                else:
                    # Vertical line
                    draw.rectangle(
                        (sx, sy, sx + thickness, sy + size),
                        fill=color
                    )
            elif shape_type == "triangle":
                points = [
                    (sx, sy),
                    (sx + random.randint(-size, size), sy + size),
                    (sx + size, sy + random.randint(-size, size))
                ]
                draw.polygon(points, fill=color)
        
        # Convert image to RGBA for compositing
        if image.mode != "RGBA":
            image = image.convert("RGBA")
        
        # Composite overlay onto image
        result = Image.alpha_composite(image, overlay)
        
        # Convert back to RGB for final output
        return result.convert("RGB")
