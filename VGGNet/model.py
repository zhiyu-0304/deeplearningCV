import torch
import torch.nn as nn

class VGG(nn.Module):
    def __init__(self,num_classes=1000,init_weights=False):
        super(VGG, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),nn.ReLU(True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),nn.ReLU(True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),nn.ReLU(True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),nn.ReLU(True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(256, 512, kernel_size=3, padding=1),nn.ReLU(True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),nn.ReLU(True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),nn.ReLU(True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),nn.ReLU(True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(512*7*7, 4096),
            nn.ReLU(True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, num_classes),
        )
        if init_weights:
            self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, start_dim=1)
        x = self.classifier(x)
        return x

model = VGG(num_classes=1000,init_weights=True)
print(model)