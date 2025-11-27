import os
import math
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


class BearingAutoencoder(nn.Module):
    def __init__(
        self,
        input_size: int = 8,
        latent_size: int = 4,
        hidden_size: int = 16,
    ):

        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, latent_size),
            nn.ReLU(),
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, input_size),
        )

    def forward(self, x):
        z = self.encoder(x)    # x: (batch, 8)
        out = self.decoder(z)  # (batch, 8)
        return out


class BearingDataset(Dataset):
    def __init__(self, X: np.ndarray):
        """
        X: shape (N, 8)
        Autoencoder: target = input
        """
        self.X = torch.from_numpy(X).float()

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        x = self.X[idx]  # (8,)
        return {
            "x": x,
            "y": x,  # target is input
        }


# ==========================
# 3. LOAD DATA TỪ CSV ĐÃ GỘP
# ==========================

def _load_bearing_dataframe(csv_path: str = "processed/bearing_merged_raw.csv") -> pd.DataFrame:
    """
    Đọc file CSV đã gộp sẵn:
      - Mỗi dòng là 1 mẫu, có ít nhất 8 cột cảm biến
      - Nếu còn cột khác (timestamp, ...) thì mình chỉ giữ cột numeric
    """

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Không tìm thấy file CSV: {csv_path}")

    df = pd.read_csv(csv_path)

    # Chỉ lấy các cột numeric (giả định 8 cột cảm biến đều là numeric)
    num_df = df.select_dtypes(include=[np.number])

    if num_df.shape[1] < 8:
        raise ValueError(
            f"File {csv_path} có {num_df.shape[1]} cột numeric, nhưng kỳ vọng >= 8."
        )

    # Nếu có nhiều hơn 8 cột numeric, cứ lấy 8 cột đầu
    num_df = num_df.iloc[:, :8]

    # Đặt tên cột chuẩn nếu muốn
    num_df.columns = [
        "B1_a",
        "B1_b",
        "B2_a",
        "B2_b",
        "B3_a",
        "B3_b",
        "B4_a",
        "B4_b",
    ]

    # Làm tròn 4 chữ số thập phân cho đồng nhất
    num_df = num_df.round(4)

    return num_df


def _split_partitions(values: np.ndarray, partition_id: int, num_partitions: int):
    """
    Chia dữ liệu theo partition_id (contiguous, không shuffle)
    values: (T, 8)
    """
    N = values.shape[0]
    part_size = math.ceil(N / num_partitions)
    start = partition_id * part_size
    end = min(start + part_size, N)

    if start >= N:
        raise RuntimeError(
            f"partition_id={partition_id} vượt quá số mẫu. N={N}, part_size={part_size}"
        )

    return values[start:end]


def load_data(
    partition_id: int,
    num_partitions: int,
    batch_size: int = 128,
):
    """
    Chuẩn bị DataLoader cho 1 client (partition) trong FL.

    - Đọc toàn bộ dữ liệu từ CSV (processed/bearing_merged_1.csv)
    - Lấy các cột numeric (8 cột cảm biến)
    - Chia theo partition_id
    - Split 80/20 thành train/test
    - Trả về: trainloader, testloader
    """

    # 1) Load full data từ CSV
    df = _load_bearing_dataframe("processed/bearing_merged_raw.csv")
    values = df.values  # shape (T, 8)

    N = values.shape[0]
    if N == 0:
        raise RuntimeError("CSV không có dữ liệu.")

    # 2) Chia theo partition
    values_part = _split_partitions(values, partition_id, num_partitions)

    # 3) Train/Test split 80/20 (không shuffle vì time-like)
    n_train = int(len(values_part) * 0.8)
    train_vals = values_part[:n_train]
    test_vals = values_part[n_train:]

    train_dataset = BearingDataset(train_vals)
    test_dataset = BearingDataset(test_vals)

    trainloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    testloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return trainloader, testloader


# ==========================
# 4. HÀM train / test CHO FLOWER
# ==========================

def train(net: nn.Module, trainloader: DataLoader, epochs: int, lr: float, device):
    """
    Train autoencoder trên dữ liệu local.
    Loss: MSE(x̂, x).
    """
    net.to(device)
    criterion = nn.MSELoss().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)

    net.train()
    running_loss = 0.0
    num_batches = 0

    for _ in range(epochs):
        for batch in trainloader:
            x = batch["x"].to(device)  # (batch, 8)
            y = batch["y"].to(device)  # (batch, 8)  (chính là x)

            optimizer.zero_grad()
            outputs = net(x)           # (batch, 8)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            num_batches += 1

    avg_train_loss = running_loss / max(num_batches, 1)
    avg_train_loss = round(float(avg_train_loss), 4)  # precision = 4

    return avg_train_loss


def test(net: nn.Module, testloader: DataLoader, device):
    """
    Đánh giá autoencoder trên dữ liệu local.
    Trả về:
      - avg MSE (precision=4)
      - dummy_metric (0.0 để tương thích Flower)
    """
    net.to(device)
    criterion = nn.MSELoss().to(device)

    net.eval()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch in testloader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            outputs = net(x)
            loss = criterion(outputs, y)
            total_loss += loss.item()
            num_batches += 1

    avg_loss = total_loss / max(num_batches, 1)
    avg_loss = round(float(avg_loss), 4)

    dummy_metric = 0.0
    return avg_loss, dummy_metric
