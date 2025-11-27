import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from flwr_demo.task import (
    BearingAutoencoder,  # ✅ đổi LSTMRegressor -> BearingAutoencoder
    load_data,
    train as train_fn,
    test as test_fn,
)

# Flower ClientApp
app = ClientApp()


@app.train()
def train(msg: Message, context: Context):
    """Train the model on local data (autoencoder)."""

    # 1. Khởi tạo model Autoencoder
    model = BearingAutoencoder()

    # 2. Load weights từ server (state_dict dạng torch)
    #    Round đầu tiên: server gửi init state_dict
    state_dict = msg.content["arrays"].to_torch_state_dict()
    if state_dict:  # phòng khi rỗng
        model.load_state_dict(state_dict)

    # 3. Thiết lập device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # 4. Load dữ liệu local cho partition tương ứng
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]

    # batch_size đang dùng default trong load_data (128), có thể chỉnh thêm nếu muốn
    trainloader, _ = load_data(partition_id, num_partitions)

    # 5. Hyperparameters từ server
    local_epochs = context.run_config["local-epochs"]
    lr = msg.content["config"]["lr"]

    # 6. Train local (MSE(x̂, x), đã round 4 trong task.py)
    train_loss = train_fn(
        model,
        trainloader,
        local_epochs,
        lr,
        device,
    )

    # 7. Đóng gói lại weights gửi về server
    model_record = ArrayRecord(model.state_dict())

    # 8. Metrics gửi về server
    metrics = {
        "train_loss": train_loss,
        "num-examples": len(trainloader.dataset),
    }
    metric_record = MetricRecord(metrics)

    content = RecordDict({"arrays": model_record, "metrics": metric_record})
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context):
    """Evaluate the model on local data (autoencoder)."""

    # 1. Khởi tạo model Autoencoder
    model = BearingAutoencoder()

    # 2. Load global weights từ server
    state_dict = msg.content["arrays"].to_torch_state_dict()
    if state_dict:
        model.load_state_dict(state_dict)

    # 3. Device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # 4. Load dữ liệu test cho partition này
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    _, valloader = load_data(partition_id, num_partitions)

    # 5. Gọi hàm test trong task.py (trả về avg_loss, dummy_metric)
    eval_loss, eval_dummy = test_fn(
        model,
        valloader,
        device,
    )

    # 6. Gửi metrics về server
    metrics = {
        "eval_loss": eval_loss,        # MSE (round 4)
        "eval_metric": eval_dummy,     # hiện là 0.0 (dummy)
        "num-examples": len(valloader.dataset),
    }
    metric_record = MetricRecord(metrics)

    content = RecordDict({"metrics": metric_record})
    return Message(content=content, reply_to=msg)
