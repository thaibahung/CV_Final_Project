import torch
import torch.nn as nn
from torchvision import models

class MultiTaskResNet50(nn.Module):
    def __init__(self, pretrained=True):
        super(MultiTaskResNet50, self).__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet50(weights=weights)
        
        in_features = self.backbone.fc.in_features
        # Remove original fully connected layer
        self.backbone.fc = nn.Identity()
        
        # Age Head (117 classes)
        self.age_head = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 117)
        )
        
        # Gender Head (Binary)
        self.gender_head = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        features = self.backbone(x)
        age_out = self.age_head(features)
        gender_out = self.gender_head(features)
        return age_out, gender_out


class MultiTaskVGG(nn.Module):
    def __init__(self, version='vgg16', pretrained=True):
        super(MultiTaskVGG, self).__init__()
        
        if version == 'vgg16':
            weights = models.VGG16_Weights.DEFAULT if pretrained else None
            self.backbone = models.vgg16(weights=weights)
        elif version == 'vgg19':
            weights = models.VGG19_Weights.DEFAULT if pretrained else None
            self.backbone = models.vgg19(weights=weights)
        else:
            raise ValueError("Version must be vgg16 or vgg19")
            
        # VGG classifier ends with Linear(4096, 1000)
        # We want to replace it.
        in_features = self.backbone.classifier[-1].in_features # 4096
        self.backbone.classifier[-1] = nn.Identity()
        
        self.age_head = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 117)
        )
        
        self.gender_head = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        features = self.backbone(x)
        age_out = self.age_head(features)
        gender_out = self.gender_head(features)
        return age_out, gender_out
