"""Main attack pipeline orchestrating the entire workflow."""

import json
import random
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
from PIL import Image
from tqdm import tqdm

from .config import Config
from .alpr_interface import ALPRInterface
from .attacks import get_attack
from .svg_export import SVGExporter
from .utils import read_yolo_label, yolo_to_bbox, read_xml_label, find_label_file_v2


class AttackPipeline:
    """Main pipeline for generating adversarial attacks on license plates."""
    
    def __init__(self, config: Config):
        """Initialize attack pipeline.
        
        Args:
            config: Configuration object
        """
        self.config = config
        
        # Set random seeds for reproducibility
        if config.random_seed is not None:
            random.seed(config.random_seed)
            np.random.seed(config.random_seed)
        
        print("  - Initializing ALPR Interface...")
        # Initialize ALPR interface
        self.alpr = ALPRInterface(
            sdk_path=config.alpr_sdk_path,
            assets_path=config.alpr_sdk_path / "assets"
        )
        print("  - Initializing SVG Exporter...")
        
        # Initialize SVG exporter
        self.svg_exporter = SVGExporter(
            dpi=config.svg_resolution,
            color_mode=config.color_gamut
        )
        
        # Create output directories
        self.output_images = config.output_dir / "images"
        self.output_printable = config.output_dir / "printable"
        self.output_metadata = config.output_dir / "metadata"
        
        for dir in [self.output_images, self.output_printable, self.output_metadata]:
            dir.mkdir(parents=True, exist_ok=True)
        
        print(f"  - Initializing Attack Method: {config.attack_method}...")
        # Initialize attack method
        attack_class = get_attack(config.attack_method)
        self.attack = attack_class(
            config=config,
            iterations=config.max_iterations,
            verbose=config.verbose
        )
        print("✓ Pipeline initialization complete")
    
    def run(self) -> Dict[str, Any]:
        """Execute the attack pipeline.
        
        Returns:
            Summary statistics
        """
        # Find input images
        input_images = self._get_input_images()
        
        if not input_images:
            raise ValueError(f"No images found in {self.config.input_dir}")
        
        print(f"\n🎯 Starting ALPR Jammer Pipeline")
        print(f"  Input: {len(input_images)} images")
        print(f"  Attack: {self.config.attack_method}")
        print(f"  Mode: {self.config.attack_mode}")
        print(f" Output: {self.config.output_dir}\n")
        
        # Process each image
        results = []
        for img_path in tqdm(input_images, desc="Processing images"):
            try:
                result = self._process_image(img_path)
                results.append(result)
            except Exception as e:
                print(f"\n⚠️  Error processing {img_path.name}: {e}")
                continue
        
        # Compute summary statistics
        summary = self._compute_summary(results)
        
        # Save summary
        summary_path = self.config.output_dir / "summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n✅ Pipeline complete!")
        print(f"  Processed: {len(results)}/{len(input_images)} images")
        print(f"  Detection evasion rate: {summary['detection_evasion_rate']:.1%}")
        print(f"  Recognition confusion rate: {summary['recognition_confusion_rate']:.1%}")
        print(f"  Avg confidence reduction: {summary['avg_confidence_reduction']:.3f}")
        if 'avg_lpips' in summary:
            print(f"  Visual Quality (LPIPS): {summary['avg_lpips']:.4f}")
        elif 'avg_ssim' in summary:
            print(f"  Visual Quality (SSIM): {summary['avg_ssim']:.3f}")
        print(f"  Summary saved to: {summary_path}\n")
        
        return summary
    
    def _get_input_images(self) -> List[Path]:
        """Get list of input images from config directory.
        
        Returns:
            List of image paths
        """
        input_dir = Path(self.config.input_dir)
        
        # Support both flat directory and YOLO dataset structure
        image_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        images = []
        
        # Check for images/ subdirectory (YOLO format)
        images_dir = input_dir / "images"
        if images_dir.exists():
            images.extend([
                p for p in images_dir.rglob("*")
                if p.suffix.lower() in image_exts
            ])
        else:
            # Flat directory
            images.extend([
                p for p in input_dir.rglob("*")
                if p.suffix.lower() in image_exts
            ])
        
        return sorted(images)
    
    def _process_image(self, img_path: Path) -> Dict[str, Any]:
        """Process a single image.
        
        Args:
            img_path: Path to input image
            
        Returns:
            Dictionary with results
        """
        # Load image
        original = Image.open(img_path).convert("RGB")
        
        # Evaluate original with ALPR
        original_result = self.alpr.evaluate(original)
        
        # Detect plate region and ground truth name
        plate_region, gt_name = self._extract_plate_region(original, img_path, original_result)
        
        # Generate adversarial perturbation
        attacked = self.attack.generate_perturbation(
            image=original,
            plate_region=plate_region,
            alpr_evaluator=self.alpr
        )
        
        # Evaluate attacked image
        attacked_result = self.alpr.evaluate(attacked)
        
        # Calculate perceptual metrics
        perceptual_metrics = self.attack.calculate_perceptual_loss(original, attacked)
        
        # Calculate attack success
        attack_metrics = self.alpr.calculate_attack_success(
            original_result,
            attacked_result
        )
        
        # Save outputs
        output_name = img_path.stem
        
        # Save perturbed image
        attacked.save(self.output_images / f"{output_name}_attacked.png")
        
        # Save SVG if enabled
        if self.config.svg_export:
            svg_path = self.output_printable / f"{output_name}.svg"
            self.svg_exporter.export_pattern(
                attacked,
                svg_path,
                plate_region=plate_region,
                include_guides=True
            )
        
        # Save metadata
        metadata = {
            "original_image": str(img_path),
            "attack_method": self.config.attack_method,
            "attack_mode": self.config.attack_mode,
            "plate_region": plate_region,
            "ground_truth_name": gt_name,
            "original_detection": original_result,
            "attacked_detection": attacked_result,
            "attack_metrics": attack_metrics,
            "perceptual_metrics": perceptual_metrics,
            "config": self.config.to_dict()
        }
        
        with open(self.output_metadata / f"{output_name}.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        return metadata
    
    def _extract_plate_region(
        self,
        image: Image.Image,
        img_path: Path,
        alpr_result: Dict[str, Any]
    ) -> tuple[tuple[int, int, int, int] | None, str | None]:
        """Extract plate region and optional ground truth name.
        
        Priority:
        1. Ground truth labels (XML or YOLO)
        2. ALPR detection
        3. Fallback to center region estimate
        
        Returns:
            Tuple of (bbox, plate_name)
        """
        width, height = image.size
        
        # Priority 1: Try to read ground truth label
        label_file, label_format = find_label_file_v2(img_path)
        
        if label_file:
            if label_format == 'xml':
                objects = read_xml_label(label_file)
                if objects:
                    obj = objects[0]
                    xmin, ymin, xmax, ymax = obj["bbox"]
                    x, y, w, h = xmin, ymin, xmax - xmin, ymax - ymin
                    name = obj["name"]
                    if self.config.verbose:
                        print(f"  Using XML ground truth: {name} at ({x}, {y}, {w}, {h})")
                    return (x, y, w, h), name
            
            elif label_format == 'yolo':
                plates = read_yolo_label(label_file)
                if plates:
                    class_id, cx, cy, w_norm, h_norm = plates[0]
                    x, y, w, h = yolo_to_bbox(cx, cy, w_norm, h_norm, width, height)
                    if self.config.verbose:
                        print(f"  Using YOLO ground truth: ({x}, {y}, {w}, {h})")
                    return (x, y, w, h), None
        
        # Priority 2: Try to get from ALPR detection
        if alpr_result["num_plates"] > 0:
            plate = alpr_result["plates"][0]
            if "warpedBox" in plate:
                wb = plate["warpedBox"]
                x_coords = [wb[0], wb[2], wb[4], wb[6]]
                y_coords = [wb[1], wb[3], wb[5], wb[7]]
                
                x = int(min(x_coords))
                y = int(min(y_coords))
                w = int(max(x_coords) - x)
                h = int(max(y_coords) - y)
                
                return (x, y, w, h), None
        
        # Priority 3: Fallback to center region estimate
        x = width // 4
        y = height // 3
        w = width // 2
        h = height // 4
        
        return (x, y, w, h), None
    
    def _compute_summary(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute summary statistics from results.
        
        Args:
            results: List of result dictionaries
            
        Returns:
            Summary statistics dictionary
        """
        if not results:
            return {
                "total_images": 0,
                "detection_evasion_rate": 0.0,
                "recognition_confusion_rate": 0.0,
                "avg_confidence_reduction": 0.0,
                "avg_ssim": 0.0,
                "avg_psnr": 0.0,
                "avg_lpips": 0.0,
                "config": self.config.to_dict()
            }
        
        # Aggregate metrics
        detection_evasions = [
            r["attack_metrics"]["detection_evasion_success"]
            for r in results
        ]
        recognition_confusions = [
            r["attack_metrics"]["recognition_confusion_success"]
            for r in results
        ]
        confidence_reductions = [
            r["attack_metrics"]["confidence_reduction"]
            for r in results
        ]
        ssims = [r["perceptual_metrics"].get("ssim", 0.0) for r in results]
        psnrs = [r["perceptual_metrics"].get("psnr", 0.0) for r in results]
        lpips_vals = [r["perceptual_metrics"].get("lpips") for r in results]
        lpips_vals = [v for v in lpips_vals if v is not None]
        
        summary = {
            "total_images": len(results),
            "detection_evasion_rate": float(np.mean(detection_evasions)),
            "recognition_confusion_rate": float(np.mean(recognition_confusions)),
            "avg_confidence_reduction": float(np.mean(confidence_reductions)),
            "avg_ssim": float(np.mean(ssims)),
            "avg_psnr": float(np.mean(psnrs)),
        }
        
        if lpips_vals:
            summary["avg_lpips"] = float(np.mean(lpips_vals))
            
        summary["config"] = self.config.to_dict()
        return summary
