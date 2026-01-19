"""Utilities for reading Pascal VOC XML format label files."""

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Dict, Any, Tuple


def read_xml_label(xml_path: str | Path) -> List[Dict[str, Any]]:
    """Read Pascal VOC XML label file.
    
    Args:
        xml_path: Path to .xml label file
        
    Returns:
        List of objects found in the XML, each with:
        - name: The plate text (from <name> tag)
        - bbox: (xmin, ymin, xmax, ymax) in pixels
    """
    xml_path = Path(xml_path)
    if not xml_path.exists():
        return []
    
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        objects = []
        for obj in root.findall('object'):
            name = obj.find('name').text
            bndbox = obj.find('bndbox')
            
            xmin = int(bndbox.find('xmin').text)
            ymin = int(bndbox.find('ymin').text)
            xmax = int(bndbox.find('xmax').text)
            ymax = int(bndbox.find('ymax').text)
            
            objects.append({
                "name": name,
                "bbox": (xmin, ymin, xmax, ymax)
            })
            
        return objects
    except Exception as e:
        print(f"Error parsing XML {xml_path}: {e}")
        return []


def find_label_file_v2(image_path: Path) -> Tuple[Path | None, str]:
    """Find corresponding label file (YOLO .txt or VOC .xml).
    
    Args:
        image_path: Path to image file
        
    Returns:
        Tuple of (label_path, format) where format is 'yolo', 'xml', or 'none'
    """
    # 1. Try XML (New format)
    xml_path = image_path.with_suffix('.xml')
    if xml_path.exists():
        return xml_path, 'xml'
    
    # 2. Try YOLO (Old format)
    # Check same directory
    yolo_path = image_path.with_suffix('.txt')
    if yolo_path.exists():
        return yolo_path, 'yolo'
    
    # Check labels/ subdirectory
    yolo_labels_path = Path(str(image_path).replace('/images/', '/labels/').replace('\\images\\', '\\labels\\'))
    yolo_labels_path = yolo_labels_path.with_suffix('.txt')
    if yolo_labels_path.exists():
        return yolo_labels_path, 'yolo'
    
    return None, 'none'
