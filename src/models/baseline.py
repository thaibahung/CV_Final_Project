import torch.nn as nn

class MultiTaskCNN(nn.Module):
    def __init__(self):
        super(MultiTaskCNN, self).__init__()
        
        # Input: 3x224x224
        
        # Block 1
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(2, 2) # 112x112
        )
        
        # Block 2
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(2, 2) # 56x56
        )
        
        # Block 3
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.MaxPool2d(2, 2) # 28x28
        )
        
        # Block 4
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(256),
            nn.MaxPool2d(2, 2) # 14x14
        )
        
        # Block 5 (Added for depth)
        self.conv5 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(512),
            nn.MaxPool2d(2, 2) # 7x7
        )
        
        self.flatten = nn.Flatten()
        
        # Fully Connected Feature Extractor
        self.fc = nn.Sequential(
            nn.Linear(512 * 7 * 7, 1024),
            nn.ReLU(),
            nn.Dropout(0.5)
        )
        
        # Age Head (Regression - Output 1)
        self.age_head = nn.Sequential(
            nn.Linear(1024, 1)
            # No Softmax for regression
        )
        
        # Gender Head (Binary) - REMOVED
        # self.gender_head = nn.Sequential(
        #     nn.Linear(1024, 1),
        #     nn.Sigmoid() 
        # )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        
        x = self.flatten(x)
        x = self.fc(x)
        
        age_out = self.age_head(x)
        # gender_out = self.gender_head(x)
        
        return age_out #, gender_out
