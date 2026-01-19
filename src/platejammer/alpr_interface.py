"""Interface to ultimateALPR-SDK for evaluating attack effectiveness."""

import os
import sys
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
from PIL import Image
import ctypes


class ALPRInterface:
    """Wrapper for ultimateALPR-SDK to evaluate adversarial attacks."""
    
    def __init__(
        self,
        sdk_path: str | Path,
        assets_path: str | Path | None = None,
        config: Dict[str, Any] | None = None
    ):
        """Initialize ALPR SDK interface.
        
        Args:
            sdk_path: Path to ultimateALPR-SDK directory
            assets_path: Path to assets folder (defaults to sdk_path/assets)
            config: ALPR configuration dict
        """
        self.sdk_path = Path(sdk_path)
        self.assets_path = Path(assets_path) if assets_path else self.sdk_path / "assets"
        
        # Add SDK Python bindings and binaries to path
        python_bindings = self.sdk_path / "python"
        binaries_path = self.sdk_path / "binaries" / "windows" / "x86_64"
        
        if python_bindings.exists():
            sys.path.insert(0, str(python_bindings))
        if binaries_path.exists():
            sys.path.insert(0, str(binaries_path))
            # Critical for Windows Python 3.8+: Add DLL directory
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(str(binaries_path))
                except Exception:
                    pass
        
        # Use short paths on Windows to avoid encoding issues with non-ASCII characters
        if os.name == 'nt':
            self.assets_path_str = self._get_short_path(str(self.assets_path.absolute()))
        else:
            self.assets_path_str = str(self.assets_path.absolute())

        # Default ALPR configuration
        self.config = config or {
            "debug_level": "error",  # Reduce noise
            "assets_folder": self.assets_path_str,
            "charset": "latin",
            "num_threads": -1,
            "gpgpu_enabled": False,
            
            "detect_minscore": 0.1,
            "detect_quantization_enabled": True,
            
            "pyramidal_search_enabled": True,
            "pyramidal_search_sensitivity": 0.28,
            "pyramidal_search_minscore": 0.5,
            
            "recogn_score_type": "min",
            "recogn_minscore": 0.3,
            "recogn_rectify_enabled": False,
            "recogn_quantization_enabled": True
        }
        
        self.engine_initialized = False
        self._init_engine()

    def _get_short_path(self, long_name: str) -> str:
        """Get the 8.3 short path name for a given long path (Windows only)."""
        try:
            output_buf_size = 1024
            output_buf = ctypes.create_unicode_buffer(output_buf_size)
            _ = ctypes.windll.kernel32.GetShortPathNameW(long_name, output_buf, output_buf_size)
            return output_buf.value
        except Exception as e:
            print(f"Warning: Failed to get short path: {e}")
            return long_name
    
    def _init_engine(self) -> None:
        """Initialize the ALPR engine."""
        try:
            print("    - Importing SDK bindings...")
            import ultimateAlprSdk
            
            print("    - Calling SDK engine initialization...", flush=True)
            print(f"    - SDK Config: {json.dumps(self.config)}", flush=True)
            # Initialize engine
            result = ultimateAlprSdk.UltAlprSdkEngine_init(
                json.dumps(self.config)
            )
            
            if not result.isOK():
                print(f"    - SDK init failed: {result.phrase()}")
                raise RuntimeError(f"ALPR init failed: {result.phrase()}")
            
            self.engine_initialized = True
            self.sdk = ultimateAlprSdk
            print("    ✓ SDK successfully initialized")
            
        except ImportError as e:
            print(f"Warning: Could not import ultimateAlprSdk: {e}")
            print("  ALPR evaluation will be disabled")
            self.engine_initialized = False
        except Exception as e:
            print(f"Warning: ALPR initialization failed: {e}")
            self.engine_initialized = False
    
    def evaluate(self, image: Image.Image) -> Dict[str, Any]:
        """Evaluate image with ALPR.
        
        Args:
            image: PIL Image to evaluate
            
        Returns:
            Dictionary with:
                - num_plates: Number of plates detected
                - plates: List of plate detections (text, confidence, bbox)
                - detection_confidence: Max detection confidence (0-1)
                - recognition_confidence: Max recognition confidence (0-1)
        """
        if not self.engine_initialized:
            # Return dummy result if SDK not available
            return {
                "num_plates": 0,
                "plates": [],
                "detection_confidence": 0.0,
                "recognition_confidence": 0.0,
                "error": "ALPR not initialized"
            }
        
        try:
            # Convert image to format expected by SDK
            if image.mode not in ["RGB", "RGBA", "L"]:
                image = image.convert("RGB")
            
            # Get image type
            image_type_map = {
                "RGB": self.sdk.ULTALPR_SDK_IMAGE_TYPE_RGB24,
                "RGBA": self.sdk.ULTALPR_SDK_IMAGE_TYPE_RGBA32,
                "L": self.sdk.ULTALPR_SDK_IMAGE_TYPE_Y
            }
            image_type = image_type_map[image.mode]
            
            # Process image
            width, height = image.size
            result = self.sdk.UltAlprSdkEngine_process(
                image_type,
                image.tobytes(),
                width,
                height,
                0,  # stride
                1   # exif orientation
            )
            
            if not result.isOK():
                return {
                    "num_plates": 0,
                    "plates": [],
                    "detection_confidence": 0.0,
                    "recognition_confidence": 0.0,
                    "error": result.phrase()
                }
            
            # Parse JSON result
            result_json = json.loads(result.json())
            plates = result_json.get("plates", [])
            
            # Extract metrics
            detection_confidences = []
            recognition_confidences = []
            
            for plate in plates:
                # Get recognition confidence from character scores
                confidences = plate.get("confidences", [])
                if confidences:
                    recognition_confidences.append(np.mean(confidences) / 100.0)
                else:
                    recognition_confidences.append(plate.get("text_confidence", 0) / 100.0)
                
                # Get detection confidence (try plate-specific, then car fallback)
                det_conf = plate.get("confidence") or plate.get("score")
                if det_conf is None:
                    det_conf = plate.get("car", {}).get("confidence", 0.0)
                detection_confidences.append(det_conf / 100.0)
            
            return {
                "num_plates": len(plates),
                "plates": plates,
                "detection_confidence": max(detection_confidences) if detection_confidences else 0.0,
                "recognition_confidence": max(recognition_confidences) if recognition_confidences else 0.0
            }
            
        except Exception as e:
            return {
                "num_plates": 0,
                "plates": [],
                "detection_confidence": 0.0,
                "recognition_confidence": 0.0,
                "error": str(e)
            }
    
    def evaluate_batch(self, images: list[Image.Image]) -> list[Dict[str, Any]]:
        """Evaluate multiple images.
        
        Args:
            images: List of PIL Images
            
        Returns:
            List of evaluation results
        """
        return [self.evaluate(img) for img in images]
    
    def calculate_attack_success(
        self,
        original_result: Dict[str, Any],
        attacked_result: Dict[str, Any]
    ) -> Dict[str, float]:
        """Calculate attack success metrics.
        
        Args:
            original_result: Evaluation result for original image
            attacked_result: Evaluation result for attacked image
            
        Returns:
            Dictionary with success metrics
        """
        orig_detected = original_result["num_plates"] > 0
        attack_detected = attacked_result["num_plates"] > 0
        
        # Detection evasion success
        detection_evasion = 1.0 if (orig_detected and not attack_detected) else 0.0
        
        # Confidence reduction
        conf_reduction = (
            original_result["detection_confidence"] 
            - attacked_result["detection_confidence"]
        )
        
        # Recognition success (misread but detected)
        # The user wants "exact except for the last character"
        orig_text = self._get_best_text(original_result)
        attack_text = self._get_best_text(attacked_result)
        
        recog_confusion = 0.0
        if orig_text and attack_text:
            if len(orig_text) == len(attack_text) and len(orig_text) > 1:
                # Match all except last character
                if orig_text[:-1] == attack_text[:-1] and orig_text[-1] != attack_text[-1]:
                    recog_confusion = 1.0
        
        return {
            "detection_evasion_success": detection_evasion,
            "confidence_reduction": conf_reduction,
            "recognition_confusion_success": recog_confusion,
            "original_plates": original_result["num_plates"],
            "attacked_plates": attacked_result["num_plates"],
            "original_text": orig_text,
            "attacked_text": attack_text
        }
    
    def _get_best_text(self, result: Dict[str, Any]) -> str | None:
        """Extract the best plate text from result."""
        if result["num_plates"] > 0:
            return result["plates"][0].get("text")
        return None
    
    def __del__(self):
        """Cleanup: deinitialize the engine."""
        if self.engine_initialized:
            try:
                self.sdk.UltAlprSdkEngine_deInit()
            except:
                pass
