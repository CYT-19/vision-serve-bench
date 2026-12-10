import torch
from torch import nn


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()                      # 必寫：讓 nn.Module 先完成它自己的初始化
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(32 * 8 * 8, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))   # 卷積 → ReLU → Pooling
        x = self.pool(self.relu(self.conv2(x)))   # 卷積 → ReLU → Pooling
        x = self.flatten(x)
        x = self.fc(x)
        return x
    


if __name__ == "__main__":
    model = SmallCNN()
    x = torch.randn(64, 3, 32, 32)
    out = model(x)                              # 呼叫 model(x)，PyTorch 會自動執行 forward
    print(model)
    print(out.shape)