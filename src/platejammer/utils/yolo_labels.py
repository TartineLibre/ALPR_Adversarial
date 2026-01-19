"""Utilities for reading YOLO format label files."""

from pathlib import Path
from typing import List, Tuple


def read_yolo_label(label_path: str | Path) -> List[Tuple[int, float, float, float, float]]:
    """Read YOLO format label file.
    
    YOLO format: class_id center_x center_y width height
    All coordinates are normalized (0-1 range).
    
    Args:
        label_path: Path to .txt label file
        
    Returns:
        List of tuples (class_id, center_x, center_y, width, height)
        Empty list if file doesn't exist or is empty
    """
    label_path = Path(label_path)
    
    if not label_path.exists():
        return []
    
    plates = []
    with open(label_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split()
            if len(parts) != 5:
                continue
            
            class_id = int(parts[0])
            center_x = float(parts[1])
            center_y = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])
            
            plates.append((class_id, center_x, center_y, width, height))
    
    return plates


def yolo_to_bbox(
    center_x: float,
    center_y: float,
    width: float,
    height: float,
    img_width: int,
    img_height: int
) -> Tuple[int, int, int, int]:
    """Convert YOLO normalized coordinates to pixel bounding box.
    
    Args:
        center_x: Normalized center X (0-1)
        center_y: Normalized center Y (0-1)
        width: Normalized width (0-1)
        height: Normalized height (0-1)
        img_width: Image width in pixels
        img_height: Image height in pixels
        
    Returns:
        Tuple (x, y, w, h) in pixels where:
        - x, y: Top-left corner
        - w, h: Width and height
    """
    # Convert to pixel coordinates
    x_center_px = center_x * img_width
    y_center_px = center_y * img_height
    width_px = width * img_width
    height_px = height * img_height
    
    # Calculate top-left corner
    x = int(x_center_px - width_px / 2)
    y = int(y_center_px - height_px / 2)
    w = int(width_px)
    h = int(height_px)
    
    # Ensure bbox is within image bounds
    x = max(0, min(x, img_width - 1))
    y = max(0, min(y, img_height - 1))
    w = min(w, img_width - x)
    h = min(h, img_height - y)
    
    return (x, y, w, h)


def find_label_file(image_path: Path) -> Path | None:
    """Find corresponding YOLO label file for an image.
    
    Assumes YOLO dataset structure:
        images/image.jpg -> labels/image.txt
        
    Args:
        image_path: Path to image file
        
    Returns:
        Path to label file, or None if not found
    """
    # Replace 'images' directory with 'labels' and change extension to .txt
    label_path = Path(str(image_path).replace('/images/', '/labels/').replace('\\images\\', '\\labels\\'))
    label_path = label_path.with_suffix('.txt')
    
    if label_path.exists():
        return label_path
    
    # Try in same directory
    label_path = image_path.with_suffix('.txt')
    if label_path.exists():
        return label_path
    
    return None
