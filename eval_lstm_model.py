# eval_lstm_model.py
"""
Đánh giá mô hình Autoencoder (BearingAutoencoder) đã train với Flower.

- Đọc toàn bộ dữ liệu từ processed/bearing_merged_1.csv
- Dùng model để tái tạo lại (reconstruction)
- Tính các metric: MSE, MAE, RMSE, R^2
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from flwr_demo.task import BearingAutoencoder  # dùng model trong task.py


# ==========================
# Dataset đơn giản cho eval
# ==========================

class BearingEvalDataset(Dataset):
    def __init__(self, X: np.ndarray):
        """
        X: shape (N, 8)
        Autoencoder: target = input
        """
        self.X = torch.from_numpy(X).float()

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        x = self.X[idx]
        return x, x   # (input, target= input)


# ==========================
# Đọc CSV đã gộp
# ==========================

def load_eval_data(csv_path: str = "processed/bearing_merged_1.csv") -> np.ndarray:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Không tìm thấy file CSV: {csv_path}")

    df = pd.read_csv(csv_path)

    # Chỉ lấy các cột numeric
    num_df = df.select_dtypes(include=[np.number])

    if num_df.shape[1] < 8:
        raise ValueError(
            f"File {csv_path} có {num_df.shape[1]} cột numeric, nhưng kỳ vọng >= 8."
        )

    # Lấy 8 cột đầu tiên
    num_df = num_df.iloc[:, :8]

    # Làm tròn 4 chữ số thập phân cho đồng nhất
    num_df = num_df.round(4)

    return num_df.values  # (N, 8)


def evaluate_model(
    model_path: str = "final_model.pt",
    csv_path: str = "processed/bearing_merged_1.csv",
    batch_size: int = 256,
):
    # Thiết bị
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load data
    values = load_eval_data(csv_path)  # (N, 8)
    dataset = BearingEvalDataset(values)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # 2. Load model
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Không tìm thấy model: {model_path}")

    model = BearingAutoencoder()
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # 3. Chạy inference và gom tất cả prediction/target
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)

            outputs = model(x)

            all_preds.append(outputs.cpu().numpy())
            all_targets.append(y.cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0)  # (N, 8)
    y_pred = np.concatenate(all_preds, axis=0)    # (N, 8)

    # 4. Tính metrics (flatten toàn bộ)
    y_true_flat = y_true.reshape(-1)
    y_pred_flat = y_pred.reshape(-1)

    mse = mean_squared_error(y_true_flat, y_pred_flat)
    mae = mean_absolute_error(y_true_flat, y_pred_flat)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true_flat, y_pred_flat)

    # Làm tròn 4 chữ số thập phân
    mse = round(float(mse), 4)
    mae = round(float(mae), 4)
    rmse = round(float(rmse), 4)
    r2 = round(float(r2), 4)

    print(f"Num samples: {y_true.shape[0]}")
    print(f"MSE : {mse}")
    print(f"MAE : {mae}")
    print(f"RMSE: {rmse}")
    print(f"R²  : {r2}")


if __name__ == "__main__":
    evaluate_model()
