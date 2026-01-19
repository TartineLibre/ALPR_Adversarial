import torch
from torch.utils.data import Dataset
from pathlib import Path
from PIL import Image
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
import xml.etree.ElementTree as ET
import torchvision.transforms as T

# Standard license plate characters (uppercase + digits)
CHAR_VECTOR = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHAR_TO_IDX = {c: i for i, c in enumerate(CHAR_VECTOR)}
IDX_TO_CHAR = {i: c for i, c in enumerate(CHAR_VECTOR)}

class PlateDataset(Dataset):
    """
    Dataset for loading license plate images with XML labels.
    Extracts the plate region and the text label.
    """
    def __init__(
        self, 
        root_dir: str | Path, 
        transform: Optional[T.Compose] = None,
        max_len: int = 10,
        return_original: bool = False
    ):
        """
        Args:
            root_dir: Directory containing images and XML files
            transform: PyTorch transforms to apply to the plate crop
            max_len: Maximum length of plate text (for padding)
            return_original: If True, returns the original full image and bbox as well
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.max_len = max_len
        self.return_original = return_original
        
        # Verify char vector size
        self.num_classes = len(CHAR_VECTOR) + 1 # +1 for blank/padding
        
        # Find all XML files
        self.samples = []
        self._load_samples()
        
        print(f"Loaded {len(self.samples)} samples from {self.root_dir}")

    def _load_samples(self):
        """Finds all XML files and corresponding images."""
        xml_files = list(self.root_dir.rglob("*.xml"))
        
        for xml_path in xml_files:
            # Check for corresponding image (jpg, png, jpeg)
            img_path = None
            for ext in ['.jpg', '.jpeg', '.png']:
                temp = xml_path.with_suffix(ext)
                if temp.exists():
                    img_path = temp
                    break
            
            if img_path:
                try:
                    self.samples.append(self._parse_xml(xml_path, img_path))
                except Exception as e:
                    print(f"Warning: Failed to parse {xml_path}: {e}")

    def _parse_xml(self, xml_path: Path, img_path: Path) -> Dict[str, Any]:
        """Parses Pascal VOC XML to extract name and bbox."""
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        # Find the plate object (assuming finding first valid object with name)
        # Some annotations might just be the plate itself
        
        # We look for the 'name' tag which contains the text
        # And 'bndbox' for coordinates
        
        # NOTE: The user's XML format has <name>TEXT</name> inside <object>
        
        obj = root.find('object')
        if obj is None:
            # Maybe the top level has name? Fallback
            text = root.find('name').text if root.find('name') is not None else ""
            bbox = None # Full image
        else:
            text = obj.find('name').text
            bndbox = obj.find('bndbox')
            if bndbox is not None:
                xmin = int(float(bndbox.find('xmin').text))
                ymin = int(float(bndbox.find('ymin').text))
                xmax = int(float(bndbox.find('xmax').text))
                ymax = int(float(bndbox.find('ymax').text))
                bbox = (xmin, ymin, xmax, ymax)
            else:
                bbox = None
                
        return {
            "img_path": img_path,
            "text": text,
            "bbox": bbox
        }

    def _encode_text(self, text: str) -> torch.Tensor:
        """Encodes text to tensor of indices."""
        # clean text
        text = text.upper().strip()
        encoded = []
        for char in text:
            if char in CHAR_TO_IDX:
                encoded.append(CHAR_TO_IDX[char])
        
        # Pad with (num_classes - 1) which we'll use as 'blank' index
        # Or just use 0 padding if we handle lengths? 
        # Let's use specific class for padding
        padding_idx = len(CHAR_VECTOR) # The last index
        
        padded = encoded[:self.max_len] + [padding_idx] * (self.max_len - len(encoded))
        return torch.tensor(padded, dtype=torch.long)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_path = sample["img_path"]
        text = sample["text"]
        bbox = sample["bbox"]
        
        # Load Image
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
             # Return a dummy if fails (shouldn't happen often)
             image = Image.new("RGB", (224, 224))
        
        original_size = image.size
        
        # Crop plate if bbox exists
        plate_img = image
        if bbox:
             plate_img = image.crop(bbox)
        
        # Apply transforms
        if self.transform:
            plate_tensor = self.transform(plate_img)
        else:
            plate_tensor = T.ToTensor()(plate_img)
            
        # Encode label
        label_tensor = self._encode_text(text)
        length = len([c for c in text if c in CHAR_TO_IDX])
        
        item = {
            "image": plate_tensor,
            "label": label_tensor,
            "length": length,
            "text": text
        }
        
        if self.return_original:
            item["original_path"] = str(img_path)
            item["bbox"] = torch.tensor(bbox) if bbox else torch.tensor([0, 0, original_size[0], original_size[1]])
            
        return item

def get_transforms(img_size=(128, 64)):
    """Standard transforms for ALPR."""
    return T.Compose([
        T.Resize(img_size),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
