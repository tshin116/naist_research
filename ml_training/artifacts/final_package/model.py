import torch.nn as nn
class GestureCNN(nn.Module):
    def __init__(self, num_classes=5, dropout=0.3, input_channels=6):
        super().__init__()
        self.features=nn.Sequential(nn.Conv1d(input_channels,32,5,padding=2),nn.BatchNorm1d(32),nn.ReLU(),nn.MaxPool1d(2),nn.Conv1d(32,64,3,padding=1),nn.BatchNorm1d(64),nn.ReLU(),nn.MaxPool1d(2),nn.Conv1d(64,128,3,padding=1),nn.BatchNorm1d(128),nn.ReLU(),nn.AdaptiveAvgPool1d(1))
        self.classifier=nn.Sequential(nn.Flatten(),nn.Linear(128,64),nn.ReLU(),nn.Dropout(dropout),nn.Linear(64,num_classes))
    def forward(self,x): return self.classifier(self.features(x))
def parameter_count(model): return sum(p.numel() for p in model.parameters() if p.requires_grad)
