import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from pathlib import Path
from flwr.common import log
from logging import INFO

from pytorchexample.task import Net, load_centralized_dataset, test
from pytorchexample.async_strategy import AsyncFedAvgOCSPA

# 全局指标跟踪
rounds = []
global_accuracies = []
global_losses = []

app = ServerApp()

@app.main()
def main(grid: Grid, context: Context) -> None:
    """异步联邦学习主流程（OCSPA算法）"""
    # 读取配置参数
    num_supernodes = context.run_config.get("num-supernodes", 10)
    num_rounds = context.run_config["num-server-rounds"]
    fraction_evaluate = context.run_config["fraction-evaluate"]
    unified_lr = context.run_config["learning-rate"]
    alpha = context.run_config["alpha"]
    k = context.run_config.get("k", 5)
    agg_lr_decay = context.run_config.get("agg-lr-decay", 1.00)
    
    # OCSPA参数
    eta_max = context.run_config["eta_max"]
    tau_max = context.run_config["tau_max"]
    lyapunov_V = context.run_config["lyapunov_V"]
    cost_weight_alpha = context.run_config["cost_weight_alpha"]
    max_selected_K = context.run_config["max_selected_K"]
    max_aggregate_M = context.run_config["max_aggregate_M"]
    cost_calibrate_xi = context.run_config["cost_calibrate_xi"]

    print(f"\n异步联邦配置（OCSPA算法）：轮次={num_rounds}, K={k}, alpha={alpha}, "
          f"统一学习率={unified_lr}, eta_max={eta_max}, tau_max={tau_max}")
    print(f"OCSPA参数：V={lyapunov_V}, α={cost_weight_alpha}, K_max={max_selected_K}, M_max={max_aggregate_M}, ξ={cost_calibrate_xi}")

    # 初始化全局模型
    global_model = Net()
    arrays = ArrayRecord(global_model.state_dict())

    # 创建结果保存目录
    run_dir = Path("async_fl_results_ocspa")
    run_dir.mkdir(exist_ok=True)

    # 初始化OCSPA策略
    strategy = AsyncFedAvgOCSPA(
        k=k,
        fraction_evaluate=fraction_evaluate,
        num_supernodes=num_supernodes,
        lr=unified_lr,
        lr_decay=agg_lr_decay,
        eta_max=eta_max,
        tau_max=tau_max,
        lyapunov_V=lyapunov_V,
        cost_weight_alpha=cost_weight_alpha,
        max_selected_K=max_selected_K,
        max_aggregate_M=max_aggregate_M,
        cost_calibrate_xi=cost_calibrate_xi
    )
    strategy.set_save_path_and_run_dir(run_dir, str(run_dir))

    # 启动异步联邦学习
    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({
            "lr": unified_lr,
            "alpha": alpha,
            "model_param_size": context.run_config["model_param_size"],
            "fpo_per_minibatch": context.run_config["fpo_per_minibatch"],
            "downlink_bandwidth": context.run_config["downlink_bandwidth"],
            "downlink_snr": context.run_config["downlink_snr"],
            "compute_jitter_factor": context.run_config["compute_jitter_factor"],
            "compute_lognorm_mean": context.run_config["compute_lognorm_mean"],
            "compute_lognorm_sigma": context.run_config["compute_lognorm_sigma"],
            "min_flops": context.run_config["min_flops"],
            "max_flops": context.run_config["max_flops"],
            "uplink_bandwidth_min": context.run_config["uplink_bandwidth_min"],
            "uplink_bandwidth_max": context.run_config["uplink_bandwidth_max"],
            "uplink_snr_min": context.run_config["uplink_snr_min"],
            "uplink_snr_max": context.run_config["uplink_snr_max"],
            "local-epochs": context.run_config["local-epochs"],
            "batch-size": context.run_config["batch-size"]
        }),
        num_rounds=num_rounds,
        evaluate_fn=global_evaluate,
    )

    # 保存最终模型
    torch.save(result.arrays.to_torch_state_dict(), run_dir / "final_model_ocspa.pt")
    
    # 可视化
    plot_metrics(alpha, run_dir)
    plot_latency_metrics(strategy.round_latency_stats, run_dir, strategy)
    
    if hasattr(strategy, "aoi_client_per_round") and strategy.aoi_client_per_round:
        plot_aoi_metrics(strategy.aoi_client_per_round, strategy.aoi_update_per_round, run_dir)
    
    if hasattr(strategy, "fairness_queue_per_round") and strategy.fairness_queue_per_round:
        plot_virtual_queues(
            strategy.fairness_queue_per_round,
            strategy.staleness_queue_per_round,
            run_dir,
            eta_max,
            tau_max
        )
    
    if (hasattr(strategy, "aoi_client_per_round") and strategy.aoi_client_per_round and
        hasattr(strategy, "aoi_update_per_round") and strategy.aoi_update_per_round and
        hasattr(strategy, "selected_states_per_round") and strategy.selected_states_per_round and
        hasattr(strategy, "aggregate_states_per_round") and strategy.aggregate_states_per_round):
        plot_typical_client_aoi_timeline(
            aoi_client_per_round=strategy.aoi_client_per_round,
            aoi_update_per_round=strategy.aoi_update_per_round,
            selected_states_per_round=strategy.selected_states_per_round,
            aggregate_states_per_round=strategy.aggregate_states_per_round,
            save_dir=run_dir,
            eta_max=eta_max,
            tau_max=tau_max,
            num_typical_clients=3
        )
    
    # 客户端异构性统计
    if hasattr(strategy, "client_latency_log"):
        all_flops = [
            entry["client_flops"] 
            for entry in strategy.client_latency_log 
            if "client_flops" in entry
        ]
        all_comm_latency = [
            entry["comm_latency"] 
            for entry in strategy.client_latency_log 
            if "comm_latency" in entry
        ]
        
        if all_flops and all_comm_latency:
            print("\n===== 客户端异构性统计 =====")
            print("\n【算力分布】")
            print(f"客户端数量：{len(all_flops)}")
            print(f"最小算力：{min(all_flops):.1f} GFLOPs")
            print(f"最大算力：{max(all_flops):.1f} GFLOPs")
            print(f"平均算力：{np.mean(all_flops):.1f} GFLOPs")
            print(f"算力标准差：{np.std(all_flops):.1f}")
            
            print("\n【通信时延分布】")
            print(f"最小通信时延：{min(all_comm_latency):.4f} 秒")
            print(f"最大通信时延：{max(all_comm_latency):.4f} 秒")
            print(f"平均通信时延：{np.mean(all_comm_latency):.4f} 秒")
            print(f"通信时延标准差：{np.std(all_comm_latency):.4f}")

def global_evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
    """全局评估逻辑"""
    model = Net()
    model.load_state_dict(arrays.to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    test_dataloader = load_centralized_dataset()
    test_loss, test_acc = test(model, test_dataloader, device)

    rounds.append(server_round)
    global_accuracies.append(test_acc)
    global_losses.append(test_loss)

    print(f"第{server_round}轮全局评估：准确率={test_acc:.4f}, 损失={test_loss:.4f}")
    return MetricRecord({"accuracy": test_acc, "loss": test_loss})

def plot_metrics(alpha: float, save_dir: Path) -> None:
    """可视化模型性能指标"""
    plt.rcParams["font.family"] = ["SimHei", "SimSun"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(rounds, global_accuracies, marker='o', color='blue', label='全局准确率')
    plt.title(f'全局准确率 (alpha={alpha}, OCSPA算法)')
    plt.xlabel('训练轮次')
    plt.ylabel('准确率')
    plt.grid(linestyle='--', alpha=0.7)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(rounds, global_losses, marker='s', color='red', label='全局损失')
    plt.title(f'全局损失 (alpha={alpha}, OCSPA算法)')
    plt.xlabel('训练轮次')
    plt.ylabel('损失值')
    plt.grid(linestyle='--', alpha=0.7)
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_dir / f'fl_metrics_alpha_{alpha}_ocspa.png', dpi=300)
    print(f"模型性能可视化结果已保存至：{save_dir / f'fl_metrics_alpha_{alpha}_ocspa.png'}")
    plt.close()

def plot_latency_metrics(round_latency_stats: dict, save_dir: Path, strategy) -> None:
    """可视化轮次时延与通信时延分布"""
    plt.rcParams["font.family"] = ["SimHei", "SimSun"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.figure(figsize=(15, 6))

    # 子图1：轮次聚合时延变化
    plt.subplot(1, 2, 1)
    valid_rounds = [r for r in round_latency_stats if round_latency_stats[r]["aggregate_latency"] > 0]
    valid_rounds.sort()
    latencies = [round_latency_stats[r]["aggregate_latency"] for r in valid_rounds]
    plt.plot(valid_rounds, latencies, marker='^', color='green', linewidth=2, label='轮次聚合时延（OCSPA）')
    plt.title('轮次聚合时延变化（OCSPA算法）')
    plt.xlabel('训练轮次')
    plt.ylabel('时延（秒）')
    plt.grid(linestyle='--', alpha=0.7)
    plt.legend()

    # 子图2：客户端通信时延分布直方图
    plt.subplot(1, 2, 2)
    if hasattr(strategy, "client_latency_log"):
        comm_latencies = [
            entry["comm_latency"] 
            for entry in strategy.client_latency_log 
            if "comm_latency" in entry
        ]
        if comm_latencies:
            plt.hist(comm_latencies, bins=10, color='orange', alpha=0.7, edgecolor='black')
            plt.title('客户端通信时延分布（OCSPA算法）')
            plt.xlabel('通信时延（秒）')
            plt.ylabel('客户端数量')
            plt.grid(linestyle='--', alpha=0.7, axis='y')

    plt.tight_layout()
    plt.savefig(save_dir / 'latency_metrics_ocspa.png', dpi=300)
    print(f"时延可视化结果已保存至：{save_dir / 'latency_metrics_ocspa.png'}")
    plt.close()

def plot_aoi_metrics(aoi_client_per_round: list, aoi_update_per_round: list, save_dir: Path) -> None:
    plt.rcParams["font.family"] = ["SimHei", "SimSun"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.figure(figsize=(10, 6))

    rounds = [r["round"] for r in aoi_client_per_round]
    aoi_client_avg = [np.mean(list(r["aoi_client"].values())) for r in aoi_client_per_round]
    aoi_update_avg = [np.mean(list(r["aoi_update"].values())) for r in aoi_update_per_round]

    plt.plot(rounds, aoi_client_avg, marker='o', color='blue', label='AOI_of_client（平均值）')
    plt.plot(rounds, aoi_update_avg, marker='s', color='green', label='AOI_of_update（平均值）')
    plt.title('所有客户端的AOI指标平均值随轮次演变（OCSPA算法）')
    plt.xlabel('训练轮次')
    plt.ylabel('AOI平均值')
    plt.grid(linestyle='--', alpha=0.7)
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_dir / 'aoi_metrics_ocspa.png', dpi=300)
    print(f"AOI指标可视化结果已保存至：{save_dir / 'aoi_metrics_ocspa.png'}")
    plt.close()

def plot_virtual_queues(fairness_queue_per_round: list, staleness_queue_per_round: list, 
                       save_dir: Path, eta_max: float, tau_max: float) -> None:
    plt.rcParams["font.family"] = ["SimHei", "SimSun"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.figure(figsize=(12, 6))

    rounds = [r["round"] for r in fairness_queue_per_round]
    h_avg = [np.mean(list(r["fairness_queue"].values())) for r in fairness_queue_per_round]
    q_avg = [np.mean(list(r["staleness_queue"].values())) for r in staleness_queue_per_round]

    plt.subplot(1, 2, 1)
    plt.plot(rounds, h_avg, marker='o', color='red', label=f'H队列（η_max={eta_max}）')
    plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    plt.title('公平性队列H平均值随轮次演变（OCSPA算法）')
    plt.xlabel('训练轮次')
    plt.ylabel('H平均值')
    plt.grid(linestyle='--', alpha=0.7)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(rounds, q_avg, marker='s', color='purple', label=f'Q队列（τ_max={tau_max}）')
    plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    plt.title('陈旧队列Q平均值随轮次演变（OCSPA算法）')
    plt.xlabel('训练轮次')
    plt.ylabel('Q平均值')
    plt.grid(linestyle='--', alpha=0.7)
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_dir / 'virtual_queues_ocspa.png', dpi=300)
    print(f"虚拟队列可视化结果已保存至：{save_dir / 'virtual_queues_ocspa.png'}")
    plt.close()

def plot_typical_client_aoi_timeline(
    aoi_client_per_round: list,
    aoi_update_per_round: list,
    selected_states_per_round: list,
    aggregate_states_per_round: list,
    save_dir: Path,
    eta_max: float,
    tau_max: float,
    num_typical_clients: int = 3
) -> None:
    plt.rcParams["font.family"] = ["SimHei", "SimSun", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.figure(figsize=(14, 8))

    all_client_ids = set()
    for record in aoi_client_per_round:
        all_client_ids.update(record["aoi_client"].keys())
    all_client_ids = list(all_client_ids)
    if not all_client_ids:
        log(INFO, "【AOI可视化】无客户端数据，跳过绘制")
        return

    client_data = {}
    for cid in all_client_ids:
        client_data[cid] = {
            "rounds": [],
            "aoi_client": [],
            "aoi_update": [],
            "selected_rounds": [],
            "aggregated_rounds": []
        }

    for round_idx in range(len(aoi_client_per_round)):
        aoi_client_rec = aoi_client_per_round[round_idx]
        aoi_update_rec = aoi_update_per_round[round_idx]
        select_rec = selected_states_per_round[round_idx]
        agg_rec = aggregate_states_per_round[round_idx]
        current_round = aoi_client_rec["round"]

        for cid in all_client_ids:
            client = client_data[cid]
            if current_round not in client["rounds"]:
                client["rounds"].append(current_round)
                
                aoi_client_val = aoi_client_rec["aoi_client"].get(cid, client["aoi_client"][-1] + 1 if client["aoi_client"] else 0)
                client["aoi_client"].append(aoi_client_val)
                
                aoi_update_val = aoi_update_rec["aoi_update"].get(cid, client["aoi_update"][-1] + 1 if client["aoi_update"] else 0)
                client["aoi_update"].append(aoi_update_val)

                if select_rec["selected_states"].get(cid, 0) == 1:
                    client["selected_rounds"].append(current_round)
                if agg_rec["aggregate_states"].get(cid, 0) == 1:
                    client["aggregated_rounds"].append(current_round)

    client_select_freq = {}
    total_rounds = len(aoi_client_per_round)
    for cid in all_client_ids:
        select_count = len(client_data[cid]["selected_rounds"])
        client_select_freq[cid] = select_count / total_rounds if total_rounds > 0 else 0

    sorted_clients = sorted(all_client_ids, key=lambda x: client_select_freq[x])
    typical_clients = sorted_clients[:num_typical_clients]

    colors = ['#2E86AB', '#A23B72', '#F18F01']
    markers = ['o', 's', '^']

    for idx, cid in enumerate(typical_clients):
        client = client_data[cid]
        plt.plot(client["rounds"], client["aoi_client"], 
                color=colors[idx], marker=markers[idx], 
                linestyle='-', linewidth=2, markersize=6,
                label=f'客户端{cid} - AOI_of_client')
        plt.plot(client["rounds"], client["aoi_update"], 
                color=colors[idx], marker=markers[idx], 
                linestyle='--', linewidth=2, markersize=6,
                label=f'客户端{cid} - AOI_of_update')

        select_rounds = client["selected_rounds"]
        agg_rounds = client["aggregated_rounds"]
        select_aoi = [client["aoi_client"][client["rounds"].index(r)] for r in select_rounds]
        agg_aoi = [client["aoi_update"][client["rounds"].index(r)] for r in agg_rounds]

        plt.scatter(select_rounds, select_aoi, color=colors[idx], s=100, 
                   marker='*', edgecolors='black', linewidth=1.5,
                   label=f'客户端{cid} - 选择时刻' if idx == 0 else "")
        plt.scatter(agg_rounds, agg_aoi, color=colors[idx], s=100, 
                   marker='D', edgecolors='black', linewidth=1.5,
                   label=f'客户端{cid} - 聚合时刻' if idx == 0 else "")

    plt.axhline(y=eta_max, color='red', linestyle=':', linewidth=2, alpha=0.7,
               label=f'η_max={eta_max}（公平性约束）')
    plt.axhline(y=tau_max, color='darkgreen', linestyle=':', linewidth=2, alpha=0.7,
               label=f'τ_max={tau_max}（陈旧性约束）')

    plt.title('典型客户端AOI指标时间线（OCSPA算法）', fontsize=14, pad=20)
    plt.xlabel('训练轮次', fontsize=12)
    plt.ylabel('AOI值', fontsize=12)
    plt.grid(linestyle='--', alpha=0.7)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    plt.tight_layout()

    plt.savefig(save_dir / 'typical_client_aoi_timeline_ocspa.png', dpi=300, bbox_inches='tight')
    print(f"典型客户端AOI时间线已保存至：{save_dir / 'typical_client_aoi_timeline_ocspa.png'}")
    plt.close()