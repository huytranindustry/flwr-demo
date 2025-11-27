import torch
import numpy as np

from flwr_demo.task import BearingAutoencoder  # giống class trong task.py

MODEL_PATH = "final_model.pt"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def load_model(model_path: str = MODEL_PATH, device=DEVICE):
    model = BearingAutoencoder()
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def compute_reconstruction_error(model, x_vec: np.ndarray, device=DEVICE):
    """
    x_vec: shape (8,) - 1 vector cảm biến
    Trả về:
      - x_hat: reconstruction (numpy, shape (8,))
      - mse: reconstruction error (float)
    """
    x = torch.from_numpy(x_vec.astype(np.float32)).view(1, -1).to(device)  # (1, 8)

    with torch.no_grad():
        x_hat = model(x)  # (1, 8)

    # chuyển về numpy
    x_np = x.cpu().numpy().reshape(-1)
    x_hat_np = x_hat.cpu().numpy().reshape(-1)

    mse = np.mean((x_hat_np - x_np) ** 2)
    return x_hat_np, float(mse)


if __name__ == "__main__":
    # Vector bạn đưa
    vec = np.array([
        -0.564, -0.732, -0.122, -0.917,
        -0.976, -0.549, -0.166, -0.081
    ], dtype=np.float32)

    model = load_model()
    x_hat, mse = compute_reconstruction_error(model, vec)

    print("Input      :", np.round(vec, 4))
    print("Reconstructed:", np.round(x_hat, 4))
    print("MSE error  :", round(mse, 4))
