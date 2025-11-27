"""flwr-demo: A Flower / PyTorch app."""

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from flwr_demo.task import BearingAutoencoder

# Create ServerApp
app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp."""

    # Read run config
    num_rounds: int = context.run_config["num-server-rounds"]
    lr: float = context.run_config.get("lr", 1e-3)
    # fraction-train đặt trong pyproject.toml, map sang fraction_fit
    fraction_train: float = context.run_config.get("fraction-train", 1.0)

    # 1. Khởi tạo global model (LSTMRegressor)
    global_model = BearingAutoencoder()
    initial_arrays = ArrayRecord(global_model.state_dict())

    # 2. Khởi tạo FedAvg strategy (API mới dùng fraction_fit)
    strategy = FedAvg(
        # fraction_fit=fraction_train,   # tỉ lệ client tham gia train mỗi round
        # fraction_evaluate=1.0,         # cho tất cả client evaluate
    )

    # 3. Chạy FedAvg trong num_rounds rounds
    #    train_config sẽ được gửi xuống client → msg.content["config"]["lr"]
    result = strategy.start(
        grid=grid,
        initial_arrays=initial_arrays,
        train_config=ConfigRecord({"lr": lr}),
        num_rounds=num_rounds,
    )

    # 4. Lưu model global cuối cùng
    print("\nSaving final model to disk...")
    final_state_dict = result.arrays.to_torch_state_dict()
    torch.save(final_state_dict, "final_model.pt")

