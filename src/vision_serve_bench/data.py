from torchvision import datasets
from torchvision import transforms
from torch.utils.data import DataLoader

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

# 下載 CIFAR-10 訓練集到專案的 data/ 資料夾（第一次會下載約 170MB）
train_set = datasets.CIFAR10(root="data", train=True, download=True, transform=transform)
train_loader = DataLoader(train_set, batch_size=64, shuffle=True)

test_set = datasets.CIFAR10(root="data", train=False, download=True, transform=transform)
test_loader = DataLoader(test_set, batch_size=64, shuffle=False)

images, labels = next(iter(train_loader))
print(images.shape)
print(labels.shape) 
print(images[0].shape)     # 這一批的第 0 張圖
print(images[0][0].shape)  # 第 0 張圖的紅色通道
print(images[0][:, 0, 0])
print(len(test_set))