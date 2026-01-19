import torch
import torch.nn as nn
import torchvision.models as models

class SurrogateALPR(nn.Module):
    """
    A Proxy ALPR model to be used for White-Box adversarial attacks.
    Uses a standard ResNet backbone to predict license plate characters.
    """
    def __init__(self, num_classes: int = 37, max_len: int = 10, pretrained: bool = True):
        """
        Args:
            num_classes: Number of characters + 1 for blank/pad
            max_len: Maximum length of the license plate
            pretrained: Use ImageNet pretrained backbone
        """
        super().__init__()
        self.max_len = max_len
        self.num_classes = num_classes
        
        # Backbone: ResNet18 is usually sufficient and fast
        # We remove the final fully connected layer
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        self.features = nn.Sequential(*list(resnet.children())[:-1]) # Output: [B, 512, 1, 1]
        
        # Feature dimension of ResNet18 is 512
        self.feature_dim = 512
        
        # Classification Heads
        # We use a separate linear layer for each character position
        # This assumes plates are roughly center-aligned or the CNN learns position features
        # A more advanced version would use RNN/LSTM, but linear heads are 
        # easier to optimize against for generating noise (better gradients).
        
        # Shared intermediate layer to mix features
        self.shared_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Multi-head output: One classifier per character position
        self.heads = nn.ModuleList([
            nn.Linear(512, num_classes) for _ in range(max_len)
        ])
        
    def forward(self, x):
        # Extract features
        f = self.features(x)  # [B, 512, 1, 1]
        
        # Flatten and process
        shared = self.shared_fc(f) # [B, 512]
        
        # Predict each character
        outputs = []
        for head in self.heads:
            outputs.append(head(shared))
            
        # Stack outputs: [B, max_len, num_classes]
        return torch.stack(outputs, dim=1)

    def predict(self, x):
        """Returns decoded text strings."""
        logits = self.forward(x)
        preds = torch.argmax(logits, dim=2) # [B, max_len]
        return preds
