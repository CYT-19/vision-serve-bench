import torch
from torch import nn

from vision_serve_bench.data import get_dataloaders
from vision_serve_bench.model import SmallCNN


if __name__ == "__main__":
    # 1. 準備資料、模型、loss、optimizer
    train_loader, test_loader = get_dataloaders(batch_size=64)
    model = SmallCNN()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # 2. 訓練一個 epoch：把 50000 張圖一批一批看過一遍
    for batch_idx, (images, labels) in enumerate(train_loader):
        out = model(images)              # forward：圖片 → 10 個分數
        loss = loss_fn(out, labels)      # 算出錯了多少

        optimizer.zero_grad()            # 清掉上一批的梯度
        loss.backward()                  # 算出這一批的梯度
        optimizer.step()                 # 調整所有參數

        # 3. 每 100 批印一次進度
        if batch_idx % 100 == 0:
            print(f"batch {batch_idx}/{len(train_loader)}  loss {loss.item():.4f}")