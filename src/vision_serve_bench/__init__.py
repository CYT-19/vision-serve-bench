import torch
from torch.utils.data import TensorDataset, DataLoader

x = torch.arange(10).float()   # 10 筆資料：0, 1, ..., 9
y = x * 2                      # 標籤：每筆資料乘 2
ds = TensorDataset(x, y)

print(len(ds), ds[3])          # Dataset：總共幾筆？第 3 筆是什麼？

loader = DataLoader(ds, batch_size=4, shuffle=False)
for xb, yb in loader:
    print(xb, yb)