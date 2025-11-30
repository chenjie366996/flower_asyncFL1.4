"""pytorchexample: 支持异步FL的客户端逻辑（简化版）"""
import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict, ConfigRecord
from flwr.clientapp import ClientApp

from pytorchexample.task import Net, load_data
from pytorchexample.task import test as test_fn
from pytorchexample.task import train as train_fn

app = ClientApp()

@app.train()
def train(msg: Message, context: Context) -> Message:
    # 1. 解析服务端消息
    content = msg.content
    global_model_arrays = content["arrays"]
    global_config = content["config"]
    alpha = global_config.get("alpha", 1.0)
    client_version = global_config["global_version"]
    task_id = global_config.get("task_id")
    lr = global_config.get("lr", 0.01)
    local_epochs = global_config.get("local-epochs", 2)
    client_id = context.node_id
    
    # 2. 初始化模型并加载全局参数
    model = Net()
    global_params = global_model_arrays.to_torch_state_dict()
    model.load_state_dict(global_params)
    
    # 3. 加载本地数据
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    batch_size = context.run_config.get("batch-size", 32)
    trainloader, _ = load_data(
        partition_id=partition_id,
        num_partitions=num_partitions,
        batch_size=batch_size,
        alpha=alpha
    )
    data_size = len(trainloader.dataset)
    
    # 4. 本地训练
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)
    train_loss = train_fn(
        net=model,
        trainloader=trainloader,
        epochs=local_epochs,
        lr=lr,
        device=device
    )
    num_examples = data_size
    
    # 5. 计算参数增量
    trained_params = model.state_dict()
    delta_params = {k: trained_params[k] - global_params[k] for k in global_params.keys()}
    
    # 6. 构造回复
    trained_arrays = ArrayRecord(delta_params)
    client_metrics = MetricRecord({
        "train_loss": train_loss,
        "num-examples": num_examples,
        # 服务器已模拟时延，此处仅返回空值
        "comm_latency": 0.0,
        "compute_latency": 0.0,
        "client_total_latency": 0.0,
        "client_flops": 0.0
    })
    client_config = ConfigRecord({
        "client_version": client_version,
        "task_id": task_id,
        "client_id": str(client_id)
    })
    
    return Message(
        content=RecordDict({"arrays": trained_arrays, "metrics": client_metrics, "config": client_config}),
        reply_to=msg
    )

@app.evaluate()
def evaluate(msg: Message, context: Context):
    """评估逻辑"""
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    batch_size = context.run_config["batch-size"]
    alpha = msg.content["config"].get("alpha", 0.5)
    _, valloader = load_data(
        partition_id=partition_id,
        num_partitions=num_partitions,
        batch_size=batch_size,
        alpha=alpha
    )

    eval_loss, eval_acc = test_fn(model, valloader, device)
    metrics = {
        "eval_loss": eval_loss,
        "eval_acc": eval_acc,
        "num-examples": len(valloader.dataset),
    }
    metric_record = MetricRecord(metrics)
    return Message(content=RecordDict({"metrics": metric_record}), reply_to=msg)