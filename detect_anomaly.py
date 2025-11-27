import argparse
import os
import numpy as np
import torch

from flwr_demo.task import BearingAutoencoder, _load_bearing_dataframe


DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def load_model(model_path: str = "final_model.pt", device=DEVICE) -> BearingAutoencoder:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Không tìm thấy file model: {model_path}")

    model = BearingAutoencoder()
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def compute_reconstruction_error(model: torch.nn.Module, x_vec: np.ndarray, device=DEVICE) -> float:
    """
    x_vec: shape (8,) – 1 vector cảm biến
    Trả về:
      - mse: reconstruction error (float)
    """
    x = torch.from_numpy(x_vec.astype(np.float32)).view(1, -1).to(device)  # (1, 8)

    with torch.no_grad():
        x_hat = model(x)  # (1, 8)

    x_np = x.cpu().numpy().reshape(-1)
    x_hat_np = x_hat.cpu().numpy().reshape(-1)

    mse = np.mean((x_hat_np - x_np) ** 2)
    return float(mse)


def compute_threshold_from_data(
    model: torch.nn.Module,
    csv_path: str = "processed/bearing_merged_1.csv",
    device=DEVICE,
    quantile: float = 0.99,
):
    """
    Dùng toàn bộ dữ liệu trong CSV để:
      - Tính reconstruction error cho từng mẫu
      - Lấy threshold = quantile (mặc định: 99th percentile)
    """
    df = _load_bearing_dataframe(csv_path)
    values = df.values.astype(np.float32)  # shape (N, 8)

    errors = []

    batch_size = 256
    n = values.shape[0]

    with torch.no_grad():
        for i in range(0, n, batch_size):
            batch = values[i : i + batch_size]  # (B, 8)
            x = torch.from_numpy(batch).to(device)
            x_hat = model(x)
            x_np = x.cpu().numpy()
            x_hat_np = x_hat.cpu().numpy()
            batch_mse = np.mean((x_hat_np - x_np) ** 2, axis=1)  # (B,)
            errors.extend(batch_mse.tolist())

    errors = np.array(errors)
    mean_err = float(errors.mean())
    std_err = float(errors.std())
    thr = float(np.quantile(errors, quantile))

    return thr, mean_err, std_err


def parse_args():
    parser = argparse.ArgumentParser(description="Detect anomaly for one 8-dim vector using Autoencoder.")

    parser.add_argument(
        "--model-path",
        type=str,
        default="final_model.pt",
        help="Đường dẫn tới file model (state_dict). Mặc định: final_model.pt",
    )

    parser.add_argument(
        "--csv-path",
        type=str,
        default="processed/bearing_merged_1.csv",
        help="CSV dùng để ước lượng threshold. Mặc định: processed/bearing_merged_1.csv",
    )

    parser.add_argument(
        "--quantile",
        type=float,
        default=0.99,
        help="Phần trăm để lấy threshold (0-1), mặc định 0.99 → top 1% error là anomaly.",
    )

    parser.add_argument(
        "--vector",
        type=float,
        nargs=8,
        help="8 giá trị cảm biến, ví dụ: --vector -0.164 -0.032 -0.222 -0.117 -0.076 -0.149 -0.166 -0.081",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Nếu đã có threshold sẵn, truyền vào đây. Nếu không, script sẽ tự tính từ CSV.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    print(f"Using device: {DEVICE}")
    # 1. Load model
    model = load_model(args.model_path, DEVICE)
    print(f"✔ Đã load model từ: {args.model_path}")

    # 2. Chuẩn bị vector input
    if args.vector is None:
        # Nếu không truyền vector, dùng ví dụ mặc định
        vec = np.array(
            [-0.164, -0.032, -0.222, -0.117, -0.076, -0.149, -0.166, -0.081],
            dtype=np.float32,
        )
        print("⚠ Không truyền --vector, dùng vector ví dụ mặc định:")
    else:
        vec = np.array(args.vector, dtype=np.float32)

    print("Input vector:", np.round(vec, 4))

    # 3. Tính threshold
    if args.threshold is None:
        print(f"🔍 Chưa cung cấp threshold, tiến hành ước lượng từ CSV: {args.csv_path}")
        thr, mean_err, std_err = compute_threshold_from_data(
            model,
            csv_path=args.csv_path,
            device=DEVICE,
            quantile=args.quantile,
        )
        print(f"  → mean_error = {mean_err:.6f}")
        print(f"  → std_error  = {std_err:.6f}")
        print(f"  → threshold (q={args.quantile}) = {thr:.6f}")
        threshold = thr
    else:
        threshold = args.threshold
        print(f"✅ Dùng threshold được cung cấp: {threshold:.6f}")

    # 4. Tính reconstruction error cho vector
    mse = compute_reconstruction_error(model, vec, DEVICE)
    print(f"\nReconstruction MSE cho vector này: {mse:.6f}")

    # 5. Kết luận anomaly
    is_anomaly = mse > threshold
    label = "ANOMALY (bất thường)" if is_anomaly else "NORMAL (bình thường)"

    print(f"Ngưỡng threshold: {threshold:.6f}")
    print(f"🔎 Kết luận: {label}")


if __name__ == "__main__":
    main()
