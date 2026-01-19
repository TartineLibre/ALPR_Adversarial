import torch
import torch.nn as nn
import torchvision.models as models

class SurrogateALPR(nn.Module):
    """
    A Proxy ALPR model to be used for White-Box adversarial attacks.
    Uses a standard backbone (ResNet, VGG) to predict license plate characters.
    """
    def __init__(self, num_classes: int = 37, max_len: int = 10, pretrained: bool = True, backbone: str = "resnet18"):
        """
        Args:
            num_classes: Number of characters + 1 for blank/pad
            max_len: Maximum length of the license plate
            pretrained: Use ImageNet pretrained backbone
            backbone: "resnet18", "resnet50", or "vgg16"
        """
        super().__init__()
        self.max_len = max_len
        self.num_classes = num_classes
        self.backbone_name = backbone
        
        if backbone == "resnet18":
            resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
            self.features = nn.Sequential(*list(resnet.children())[:-1]) 
            self.feature_dim = 512
        elif backbone == "resnet50":
            resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
            self.features = nn.Sequential(*list(resnet.children())[:-1])
            self.feature_dim = 2048
        elif backbone == "vgg16":
            vgg = models.vgg16_bn(weights=models.VGG16_BN_Weights.DEFAULT if pretrained else None)
            self.features = vgg.features
            self.feature_dim = 512 * 7 * 7 # Based on 224x224 input
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Classification Heads
        self.shared_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        self.heads = nn.ModuleList([
            nn.Linear(512, num_classes) for _ in range(max_len)
        ])
        
    def forward(self, x):
        f = self.features(x)
        if self.backbone_name == "vgg16":
            # Adaptive pool to ensure feature size is consistent
            f = nn.AdaptiveAvgPool2d((7, 7))(f)
            
        shared = self.shared_fc(f)
        
        outputs = []
        for head in self.heads:
            outputs.append(head(shared))
            
        return torch.stack(outputs, dim=1)

    def predict(self, x):
        logits = self.forward(x)
        preds = torch.argmax(logits, dim=2)
        return preds
