"""SVG export utilities for printable adversarial patches."""

from pathlib import Path
from typing import Tuple
import numpy as np
from PIL import Image
import svgwrite


class SVGExporter:
    """Export adversarial perturbations as printable SVG files."""
    
    def __init__(
        self,
        dpi: int = 300,
        color_mode: str = "rgb"
    ):
        """Initialize SVG exporter.
        
        Args:
            dpi: Resolution for rasterized elements
            color_mode: Color mode ("rgb" or "cmyk")
        """
        self.dpi = dpi
        self.color_mode = color_mode
    
    def export_pattern(
        self,
        image: Image.Image,
        output_path: str | Path,
        plate_region: Tuple[int, int, int, int] | None = None,
        include_guides: bool = True
    ) -> None:
        """Export adversarial pattern as SVG.
        
        Args:
            image: Perturbed image
            output_path: Path to save SVG file
            plate_region: Optional plate bounding box for guides (x, y, w, h)
            include_guides: Whether to include alignment guides
        """
        output_path = Path(output_path)
        width, height = image.size
        
        # Create SVG document (size in mm for printing)
        # Assume 96 DPI for screen, convert to mm
        width_mm = width * 25.4 / 96
        height_mm = height * 25.4 / 96
        
        dwg = svgwrite.Drawing(
            str(output_path),
            size=(f"{width_mm}mm", f"{height_mm}mm"),
            viewBox=f"0 0 {width} {height}"
        )
        
        # Add description
        dwg.defs.add(dwg.style("""
            .perturbation { mix-blend-mode: multiply; }
            .guide { stroke: red; stroke-width: 1; stroke-dasharray: 5,5; fill: none; }
            .label { font-family: Arial; font-size: 12px; fill: red; }
        """))
        
        # Export perturbation as embedded PNG (for complex patterns)
        # For simpler shapes, could vectorize, but this ensures visual fidelity
        import base64
        import io
        
        # Save image to byte buffer
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        img_data = base64.b64encode(buffer.getvalue()).decode()
        
        # Embed image
        dwg.add(dwg.image(
            href=f"data:image/png;base64,{img_data}",
            insert=(0, 0),
            size=(width, height),
            class_="perturbation"
        ))
        
        # Add alignment guides if requested
        if include_guides and plate_region:
            x, y, w, h = plate_region
            
            # Draw bounding box
            dwg.add(dwg.rect(
                insert=(x, y),
                size=(w, h),
                class_="guide"
            ))
            
            # Add crosshairs at center
            cx, cy = x + w/2, y + h/2
            dwg.add(dwg.line(
                start=(cx - 10, cy),
                end=(cx + 10, cy),
                class_="guide"
            ))
            dwg.add(dwg.line(
                start=(cx, cy - 10),
                end=(cx, cy + 10),
                class_="guide"
            ))
            
            # Add label
            dwg.add(dwg.text(
                "Align this region with license plate",
                insert=(x, y - 5),
                class_="label"
            ))
        
        # Save SVG
        dwg.save()
    
    def export_sticker(
        self,
        original: Image.Image,
        perturbed: Image.Image,
        output_path: str | Path,
        plate_region: Tuple[int, int, int, int]
    ) -> None:
        """Export only the perturbation as a transparent sticker SVG.
        
        Args:
            original: Original image
            perturbed: Perturbed image
            output_path: Path to save SVG
            plate_region: Plate region to extract (x, y, w, h)
        """
        output_path = Path(output_path)
        x, y, w, h = plate_region
        
        # Extract plate regions
        orig_region = original.crop((x, y, x + w, y + h))
        pert_region = perturbed.crop((x, y, x + w, y + h))
        
        # Compute difference (perturbation only)
        orig_arr = np.array(orig_region, dtype=np.float32)
        pert_arr = np.array(pert_region, dtype=np.float32)
        diff = pert_arr - orig_arr
        
        # Create RGBA image with perturbation
        # Use difference as overlay with alpha based on magnitude
        alpha = np.clip(np.abs(diff).max(axis=2), 0, 255).astype(np.uint8)
        
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[:, :, :3] = np.clip(pert_arr, 0, 255).astype(np.uint8)
        rgba[:, :, 3] = alpha
        
        sticker_img = Image.fromarray(rgba, mode="RGBA")
        
        # Export as SVG with embedded PNG
        width_mm = w * 25.4 / self.dpi
        height_mm = h * 25.4 / self.dpi
        
        dwg = svgwrite.Drawing(
            str(output_path),
            size=(f"{width_mm}mm", f"{height_mm}mm"),
            viewBox=f"0 0 {w} {h}"
        )
        
        # Embed sticker image
        import base64
        import io
        
        buffer = io.BytesIO()
        sticker_img.save(buffer, format="PNG")
        img_data = base64.b64encode(buffer.getvalue()).decode()
        
        dwg.add(dwg.image(
            href=f"data:image/png;base64,{img_data}",
            insert=(0, 0),
            size=(w, h)
        ))
        
        # Add cut marks at corners
        mark_size = 5
        dwg.add(dwg.line(start=(0, 0), end=(mark_size, 0), stroke="red", stroke_width=0.5))
        dwg.add(dwg.line(start=(0, 0), end=(0, mark_size), stroke="red", stroke_width=0.5))
        dwg.add(dwg.line(start=(w, 0), end=(w-mark_size, 0), stroke="red", stroke_width=0.5))
        dwg.add(dwg.line(start=(w, 0), end=(w, mark_size), stroke="red", stroke_width=0.5))
        dwg.add(dwg.line(start=(0, h), end=(mark_size, h), stroke="red", stroke_width=0.5))
        dwg.add(dwg.line(start=(0, h), end=(0, h-mark_size), stroke="red", stroke_width=0.5))
        dwg.add(dwg.line(start=(w, h), end=(w-mark_size, h), stroke="red", stroke_width=0.5))
        dwg.add(dwg.line(start=(w, h), end=(w, h-mark_size), stroke="red", stroke_width=0.5))
        
        dwg.save()
