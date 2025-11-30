import time
import random
import uuid
import threading
import json
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional, Dict, List, Tuple
from logging import INFO
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.common import log
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAvg, Result
import math


def worker(
    grid: Grid,
    strategy: "AsyncFedAvgOCSPA",
    stop_event: threading.Event,
    task_queue: list
):
    """线程池工作线程：并行处理任务队列中的任务"""
    log(INFO, f"【工作线程 {threading.current_thread().name}】启动")
    while not stop_event.is_set():
        try:
            if task_queue:
                with strategy.queue_lock:
                    client_id, msg = task_queue.pop(0)
                
                replies = grid.send_and_receive(messages=[msg], timeout=60)
                if replies and isinstance(replies, list):
                    with strategy.queue_lock:
                        for reply in replies:
                            strategy._process_reply(reply)
                continue
            
            time.sleep(0.5)
        except Exception as e:
            log(INFO, f"【工作线程 {threading.current_thread().name}】错误: {str(e)}")
            time.sleep(1.0)
    log(INFO, f"【工作线程 {threading.current_thread().name}】已停止")


class AsyncFedAvgOCSPA(FedAvg):
    def _log_strategy_start_info(
        self,
        num_rounds: int,
        initial_arrays: ArrayRecord,
        train_config: ConfigRecord,
        evaluate_config: ConfigRecord,
    ) -> None:
        log(INFO, f"          ├── 总轮数: {num_rounds}")
        log(INFO, f"          ├── 模型参数: ArrayRecord")
        log(INFO, f"          ├── 训练配置: {dict(train_config)}")
        log(INFO, f"          ├── 评估配置: {dict(evaluate_config) if evaluate_config else '空'}")
        log(INFO, "          ├── 采样策略:")
        log(INFO, f"          │       ├── 参与比例: 训练(1.0) | 评估(0.5)")
        log(INFO, f"          │       ├── 最小节点数: 训练(2) | 评估(2)")
        log(INFO, "          └── 记录键值:")
        log(INFO, "                  ├── 权重依据: 'num-examples'")
        log(INFO, "                  ├── 模型键: 'arrays'")
        log(INFO, "                  └── 配置键: 'config'")

    def __init__(self, 
                 k: int = 3, 
                 num_supernodes: int = 10, 
                 stale_threshold: int = 500, 
                 max_workers: int = 10,
                 lr: float = 0.1,
                 lr_decay: float = 0.95,
                 eta_max: float = 5.0,  # AOI_of_client最大允许值（公平性约束）
                 tau_max: float = 3.0,  # AOI_of_update最大允许值（陈旧性约束）
                 lyapunov_V: float = 10.0,
                 cost_weight_alpha: float = 0.1,
                 max_selected_K: int = 4,
                 max_aggregate_M: int = 3,
                 cost_calibrate_xi: float = 1.0,
                 *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.k = k
        self.global_version = 0
        self.pending_updates = []
        self.best_acc_so_far = 0.0
        self.num_supernodes = num_supernodes
        self.stale_threshold = stale_threshold
        self.save_path = None
        self.run_dir = None
        self.queue_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.task_queue = []
        self.max_workers = max_workers
        self.executor = None
        self.current_arrays = None
        self.learning_rate = lr
        self.lr_decay = lr_decay

        # 时延统计变量
        self.round_latency_stats = {}  # {轮次: {"max_client_latency": 0.0, "aggregate_latency": 0.0}}
        self.client_latency_log = []  # 客户端时延明细日志
        self.current_round = 0  # 当前轮次标记

        # AOI指标变量（公式7和公式8）
        self.all_client_ids = set()  # 所有客户端ID集合
        self.aoi_client = {}  # {client_id: 当前AOI_of_client值}（公式7）
        self.aoi_client_per_round = []  # 每轮AOI_of_client快照
        self.aoi_update = {}  # {client_id: 当前AOI_of_update值}（公式8）
        self.aoi_update_per_round = []  # 每轮AOI_of_update快照
        self.current_aggregated_clients = set()  # 当前轮被聚合的客户端ID

        # 虚拟队列相关（公式18、20）
        self.eta_max = eta_max  # 公平性约束阈值（公式18）
        self.tau_max = tau_max  # 陈旧性约束阈值（公式20）
        self.fairness_queue = {}  # {client_id: H_n(t)} 公平性队列
        self.staleness_queue = {}  # {client_id: Q_n(t)} 陈旧队列
        self.fairness_queue_per_round = []  # 每轮H队列快照
        self.staleness_queue_per_round = []  # 每轮Q队列快照
        self.current_selected_states = {}  # {client_id: a_n^t} 本轮选择状态（1=选中）
        self.current_aggregate_states = {}  # {client_id: b_n^t} 本轮聚合状态（1=聚合）

        # 新增：客户端状态管理（核心改造）
        self.client_state = {}  # {client_id: "idle"|"busy"} 客户端状态：空闲/忙碌
        self.client_pending_task = {}  # {client_id: task_id} 客户端当前挂起的任务ID
        self.state_lock = threading.Lock()  # 状态管理锁

        # 初始化用于记录AOI事件的列表
        self.selected_states_per_round = []  # 记录每轮aₙᵗ（选择状态）
        self.aggregate_states_per_round = []  # 记录每轮bₙᵗ（聚合状态）

        # 历史D^t记录（用于公式14计算）
        self.historical_D = []  # 存储每轮的D^t值，格式：[D^1, D^2, ..., D^{t-1}]

        # OCSPA算法核心参数
        self.V = lyapunov_V
        self.cost_alpha = cost_weight_alpha
        self.K_max = max_selected_K
        self.M_max = max_aggregate_M
        self.xi = cost_calibrate_xi

        # 服务器侧模拟客户端异构参数存储
        self.client_hetero_params = {}  # {client_id: {"flops": ..., "uplink_bw": ..., "uplink_snr": ...}}
        # OCSPA算法中间结果存储（每轮）
        self.round_client_latency = {}  # {round: {client_id: {"comm": ..., "compute": ..., "total": ...}}}
        self.round_client_cost = {}     # {round: {client_id: cₙᵗ}}
        self.round_theta = {}           # {round: {client_id: θₙᵗ}}
        self.round_price = {}           # {round: {client_id: pₙᵗ}}
        self.round_selection_priority = {}  # {round: {client_id: gₙᵗ}}

        log(INFO, f"初始化异步策略: 陈旧阈值={stale_threshold}, 客户端总数={num_supernodes}, "
                  f"并行线程数={max_workers}, 初始学习率={lr}, "
                  f"eta_max={eta_max}, tau_max={tau_max}")
        log(INFO, f"OCSPA参数: V={lyapunov_V}, α={cost_weight_alpha}, K_max={max_selected_K}, M_max={max_aggregate_M}, ξ={cost_calibrate_xi}")

    def set_save_path_and_run_dir(self, path, run_dir):
        self.save_path = path
        self.run_dir = run_dir

    def _init_client_hetero_params(self, client_id: str, config: ConfigRecord):
        """初始化客户端异构参数（服务器侧模拟）"""
        if client_id in self.client_hetero_params:
            return
        
        # 固定种子确保参数一致
        try:
            seed = int(client_id) % (2**32 - 1)
        except ValueError:
            seed = hash(client_id) % (2**32 - 1)
        np.random.seed(seed)

        # 生成算力（对数正态分布）
        log_mean = config.get("compute_lognorm_mean", 5.0)
        log_sigma = config.get("compute_lognorm_sigma", 0.8)
        min_flops = config.get("min_flops", 10)
        max_flops = config.get("max_flops", 500)
        flops = np.exp(np.random.normal(loc=log_mean, scale=log_sigma))
        flops = np.clip(flops, min_flops, max_flops)

        # 生成上行带宽和SNR
        uplink_bw_min = config.get("uplink_bandwidth_min", 100000)
        uplink_bw_max = config.get("uplink_bandwidth_max", 5000000)
        uplink_bw = np.random.uniform(uplink_bw_min, uplink_bw_max)
        
        uplink_snr_min = config.get("uplink_snr_min", 0)
        uplink_snr_max = config.get("uplink_snr_max", 20)
        uplink_snr = np.random.uniform(uplink_snr_min, uplink_snr_max)

        self.client_hetero_params[client_id] = {
            "flops": flops,
            "uplink_bw": uplink_bw,
            "uplink_snr": uplink_snr,
            "data_size": np.random.randint(500, 2000)  # 模拟数据集大小
        }

    def _calculate_communication_latency(self, model_size: int, downlink_bw: int, uplink_bw: float, 
                                         downlink_snr: float, uplink_snr: float) -> float:
        """计算通信时延（服务器侧模拟）"""
        snr_d_linear = 10 ** (downlink_snr / 10)
        snr_u_linear = 10 ** (uplink_snr / 10)
        
        downlink_capacity = downlink_bw * math.log2(1 + snr_d_linear)
        download_latency = model_size * 8 / downlink_capacity
        
        upload_data_size = model_size / 10
        uplink_capacity = uplink_bw * math.log2(1 + snr_u_linear)
        upload_latency = upload_data_size * 8 / uplink_capacity
        
        return download_latency + upload_latency

    def _calculate_compute_latency(self, fpo_per_batch: int, client_flops: float, data_size: int, 
                                  batch_size: int, local_epochs: int, jitter_factor: float = 0.5) -> float:
        """计算计算时延（服务器侧模拟）"""
        num_batches_per_epoch = math.ceil(data_size / batch_size)
        total_batches = num_batches_per_epoch * local_epochs
        
        client_flops_per_sec = client_flops * 1e9
        min_batch_time = fpo_per_batch / client_flops_per_sec
        
        np.random.seed(int(client_flops) % (2**32 - 1))
        exponential_samples = np.random.exponential(scale=1/jitter_factor, size=total_batches)
        batch_jitter = min_batch_time * exponential_samples
        
        batch_times = min_batch_time + batch_jitter
        total_compute_latency = np.sum(batch_times)
        
        return total_compute_latency

    def _compute_client_latency(self, client_id: str, config: ConfigRecord) -> Dict[str, float]:
        """计算客户端总时延（服务器侧模拟）"""
        hetero_params = self.client_hetero_params[client_id]
        
        model_size = config.get("model_param_size", 248000)
        downlink_bw = config.get("downlink_bandwidth", 4800000)
        downlink_snr = config.get("downlink_snr", 10)
        fpo_per_batch = config.get("fpo_per_minibatch", 65000000)
        batch_size = config.get("batch-size", 128)
        local_epochs = config.get("local-epochs", 2)
        jitter_factor = config.get("compute_jitter_factor", 0.5)
        
        comm_latency = self._calculate_communication_latency(
            model_size, downlink_bw, hetero_params["uplink_bw"],
            downlink_snr, hetero_params["uplink_snr"]
        )
        
        compute_latency = self._calculate_compute_latency(
            fpo_per_batch, hetero_params["flops"], hetero_params["data_size"],
            batch_size, local_epochs, jitter_factor
        )
        
        total_latency = comm_latency + compute_latency
        
        return {
            "comm": comm_latency,
            "compute": compute_latency,
            "total": total_latency
        }

    def _ocspa_pricing_selection(self, server_round: int, config: ConfigRecord) -> List[str]:
        """OCSPA定价-选择核心逻辑（补充详细定价日志）"""
        log(INFO, f"\n===== 【OCSPA定价】轮次{server_round}开始计算 =====")
        
        # 1. 计算选择价值θₙᵗ（公式：θₙᵗ = (Hₙ(t) * (Aₙ(t)+1)) / (V * α)）
        theta = {}
        log(INFO, f"【步骤1：计算选择价值θₙᵗ】V={self.V}, α={self.cost_alpha}")
        for cid in self.all_client_ids:
            H_n = self.fairness_queue.get(cid, 0.0)
            A_n = self.aoi_client.get(cid, 0)
            theta_val = (H_n * (A_n + 1)) / (self.V * self.cost_alpha) if (self.V * self.cost_alpha) != 0 else 0.0
            theta[cid] = theta_val
            log(INFO, f"  客户端{cid}：Hₙ(t)={H_n:.4f}, Aₙ(t)={A_n} → θₙᵗ={theta_val:.6f}")
        
        self.round_theta[server_round] = theta.copy()
        log(INFO, f"【步骤1完成】所有客户端θₙᵗ：{ {cid: f'{v:.6f}' for cid, v in theta.items()} }")

        # 2. 计算客户端时延和成本（成本公式：cₙᵗ = ξ / Tₙᵗ）
        client_latency = {}
        client_cost = {}
        log(INFO, f"\n【步骤2：计算客户端成本cₙᵗ】ξ={self.xi}")
        for cid in self.all_client_ids:
            latency = self._compute_client_latency(cid, config)
            client_latency[cid] = latency
            # 成本计算：ξ除以总时延（避免除以0）
            total_latency = latency["total"] if latency["total"] > 0 else 1e-6
            cost_val = self.xi / total_latency
            client_cost[cid] = cost_val
            log(INFO, f"  客户端{cid}：总时延={total_latency:.4f}s → cₙᵗ={cost_val:.6f}")
        
        self.round_client_latency[server_round] = client_latency.copy()
        self.round_client_cost[server_round] = client_cost.copy()
        log(INFO, f"【步骤2完成】所有客户端cₙᵗ：{ {cid: f'{v:.6f}' for cid, v in client_cost.items()} }")

        # 3. 计算βₙᵗ并排序（βₙᵗ = cₙᵗ - θₙᵗ）
        beta = {}
        log(INFO, "\n【步骤3：计算βₙᵗ并排序】βₙᵗ = cₙᵗ - θₙᵗ")
        for cid in self.all_client_ids:
            beta_val = client_cost[cid] - theta[cid]
            beta[cid] = beta_val
            log(INFO, f"  客户端{cid}：cₙᵗ={client_cost[cid]:.6f} - θₙᵗ={theta[cid]:.6f} → βₙᵗ={beta_val:.6f}")
        
        # 排序βₙᵗ并取第K_max小值
        sorted_beta_items = sorted(beta.items(), key=lambda x: x[1])
        log(INFO, f"  βₙᵗ排序结果：{ [(cid, f'{v:.6f}') for cid, v in sorted_beta_items] }")
        beta_k = sorted_beta_items[min(self.K_max - 1, len(sorted_beta_items) - 1)][1] if sorted_beta_items else 0.0
        log(INFO, f"  第K_max={self.K_max}小的β值：β^t[K_max]={beta_k:.6f}")

        # 4. 计算报价pₙᵗ（公式：pₙᵗ = θₙᵗ + min{0, β^t[K_max]}，且pₙᵗ ≥ cₙᵗ）
        price = {}
        log(INFO, f"\n【步骤4：计算报价pₙᵗ】公式：pₙᵗ = max(θₙᵗ + min(0, β^t[K_max]), cₙᵗ)")
        min_beta_k = min(0.0, beta_k)
        log(INFO, f"  min(0, β^t[K_max]) = min(0, {beta_k:.6f}) = {min_beta_k:.6f}")
        for cid in self.all_client_ids:
            p_temp = theta[cid] + min_beta_k
            p_val = max(p_temp, client_cost[cid])  # 确保报价不低于成本
            price[cid] = p_val
            log(INFO, f"  客户端{cid}：θₙᵗ={theta[cid]:.6f} + {min_beta_k:.6f} = {p_temp:.6f} → 修正后pₙᵗ={p_val:.6f}（≥cₙᵗ={client_cost[cid]:.6f}）")
        
        self.round_price[server_round] = price.copy()
        log(INFO, f"【步骤4完成】所有客户端报价pₙᵗ：{ {cid: f'{v:.6f}' for cid, v in price.items()} }")

        # 5. 计算选择优先级gₙᵗ（公式：gₙᵗ = θₙᵗ - pₙᵗ）
        priority = {}
        log(INFO, "\n【步骤5：计算选择优先级gₙᵗ】公式：gₙᵗ = θₙᵗ - pₙᵗ")
        for cid in self.all_client_ids:
            g_val = theta[cid] - price[cid]
            priority[cid] = g_val
            log(INFO, f"  客户端{cid}：θₙᵗ={theta[cid]:.6f} - pₙᵗ={price[cid]:.6f} → gₙᵗ={g_val:.6f}")
        
        self.round_selection_priority[server_round] = priority.copy()
        log(INFO, f"【步骤5完成】所有客户端优先级gₙᵗ：{ {cid: f'{v:.6f}' for cid, v in priority.items()} }")

        # 6. 筛选候选客户端并选择前K_max个
        log(INFO, f"\n【步骤6：选择客户端】筛选gₙᵗ≥0的候选者，取前{self.K_max}个")
        candidate_clients = [cid for cid in self.all_client_ids if priority[cid] >= 0]
        log(INFO, f"  gₙᵗ≥0的候选客户端：{candidate_clients}")
        candidate_clients.sort(key=lambda x: priority[x], reverse=True)
        log(INFO, f"  候选客户端按优先级排序：{candidate_clients}（优先级从高到低）")
        selected_clients = candidate_clients[:self.K_max]
        log(INFO, f"  最终选中客户端（前{self.K_max}个）：{selected_clients}")

        # 确保选中的是空闲客户端
        with self.state_lock:
            idle_selected = [cid for cid in selected_clients if self.client_state.get(cid) == "idle"]
            log(INFO, f"  选中客户端中空闲状态：{idle_selected}（共{len(idle_selected)}个）")
            if len(idle_selected) < self.K_max:
                remaining_idle = [cid for cid in self.all_client_ids if self.client_state.get(cid) == "idle" and cid not in idle_selected]
                log(INFO, f"  补充其他空闲客户端：{remaining_idle[:self.K_max - len(idle_selected)]}")
                idle_selected.extend(remaining_idle[:self.K_max - len(idle_selected)])
        
        log(INFO, f"===== 【OCSPA定价】轮次{server_round}完成，最终选中{len(idle_selected)}个客户端 =====")
        return idle_selected

    def _process_reply(self, reply: Message):
        if not (reply.has_content() and all(k in reply.content for k in ["arrays", "metrics", "config"])):
            log(INFO, "【回复处理】回复缺少必要字段（arrays/metrics/config），跳过")
            return

        content = reply.content
        task_id = content["config"].get("task_id")
        client_id = content["config"].get("client_id")  # 客户端ID
        client_base_version = content["config"].get("client_version", 0)
        current_round = self.current_round  # 关联当前轮次

        # 提取客户端计算的时延数据（服务器已模拟，此处仅记录）
        metrics = content["metrics"]
        client_total_latency = metrics.get("client_total_latency", 0.0)
        comm_latency = metrics.get("comm_latency", 0.0)
        compute_latency = metrics.get("compute_latency", 0.0)
        client_flops = metrics.get("client_flops", 0.0)

        # 记录客户端时延明细
        self.client_latency_log.append({
            "task_id": task_id,
            "client_id": client_id,
            "round": current_round,
            "comm_latency": float(comm_latency),
            "compute_latency": float(compute_latency),
            "total_latency": float(client_total_latency),
            "client_flops": float(client_flops)
        })

        # 更新当前轮次的最大客户端时延
        if current_round in self.round_latency_stats:
            if client_total_latency > self.round_latency_stats[current_round]["max_client_latency"]:
                self.round_latency_stats[current_round]["max_client_latency"] = float(client_total_latency)
                log(INFO, f"【回复处理】客户端{client_id}更新轮次{current_round}最大时延: {client_total_latency:.2f}s")

        if not task_id:
            log(INFO, "【回复处理】回复缺少task_id，跳过")
            return

        current_global_version = self.global_version
        version_diff = current_global_version - client_base_version

        if version_diff > self.stale_threshold:
            log(INFO, f"【回复处理】任务{task_id}（基于v{client_base_version}）版本差{version_diff}＞阈值{self.stale_threshold}，过滤")
            # 任务失效，客户端恢复空闲
            with self.state_lock:
                if self.client_state.get(client_id) == "busy" and self.client_pending_task.get(client_id) == task_id:
                    self.client_state[client_id] = "idle"
                    self.client_pending_task[client_id] = None
                    log(INFO, f"【回复处理】任务{task_id}失效，客户端{client_id}恢复空闲状态")
            return

        self.pending_updates.append({
            "task_id": task_id,
            "params": content["arrays"],
            "num_examples": content["metrics"].get("num-examples", 1),
            "base_version": client_base_version,
            "metrics": content["metrics"],
            "receive_time": time.time(),
            "client_id": client_id,
            "config": content["config"]
        })
        log(INFO, f"【回复处理】任务{task_id}存入待聚合队列，当前队列大小: {len(self.pending_updates)}")

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> tuple[list[Message], list[str]]:
        # 标记当前轮次，初始化时延统计
        self.current_round = server_round
        self.round_latency_stats[server_round] = {"max_client_latency": 0.0, "aggregate_latency": 0.0}
        log(INFO, f"【configure_train】初始化轮次{server_round}时延统计: {self.round_latency_stats[server_round]}")

        try:
            all_client_ids = [str(node_id) for node_id in grid.get_node_ids()]
            log(INFO, f"【configure_train】从网格获取客户端ID: {all_client_ids}")
        except Exception as e:
            log(INFO, f"【configure_train】获取客户端失败: {e}，使用默认ID")
            all_client_ids = [str(i) for i in range(self.num_supernodes)]

        if not all_client_ids:
            log(INFO, f"【configure_train】无可用客户端")
            return [], []

        # 更新客户端集合，初始化新客户端的AOI、队列和状态
        with self.state_lock:
            self.all_client_ids.update(all_client_ids)
            for cid in self.all_client_ids:
                if cid not in self.aoi_client:
                    self.aoi_client[cid] = 0
                    log(INFO, f"【configure_train】初始化客户端{cid}的AOI_of_client: 0")
                if cid not in self.aoi_update:
                    self.aoi_update[cid] = 0
                    log(INFO, f"【configure_train】初始化客户端{cid}的AOI_of_update: 0")
                if cid not in self.fairness_queue:
                    self.fairness_queue[cid] = 0.0
                if cid not in self.staleness_queue:
                    self.staleness_queue[cid] = 0.0
                # 初始化客户端状态为空闲
                if cid not in self.client_state:
                    self.client_state[cid] = "idle"
                    self.client_pending_task[cid] = None
                    log(INFO, f"【configure_train】初始化客户端{cid}状态为空闲")
                # 初始化客户端异构参数
                self._init_client_hetero_params(cid, config)

        # OCSPA定价-选择流程
        selected_ids = self._ocspa_pricing_selection(server_round, config)
        log(INFO, f"【configure_train】轮次{server_round}OCSPA选中客户端: {selected_ids}")

        if not selected_ids:
            log(INFO, f"【configure_train】无选中客户端，本轮不分配任务")
            return [], []

        # 标记选中客户端为忙碌状态
        with self.state_lock:
            for cid in selected_ids:
                self.client_state[cid] = "busy"
                task_id = str(uuid.uuid4())
                self.client_pending_task[cid] = task_id
                log(INFO, f"【configure_train】客户端{cid}状态改为忙碌，任务ID: {task_id}")

        # 确定aₙᵗ（选择状态）后，立即更新AOI_of_client（公式7）
        self.current_selected_states = {cid: 0 for cid in self.all_client_ids}
        for cid in selected_ids:
            self.current_selected_states[cid] = 1  # 标记为选中（aₙᵗ=1）
        
        log(INFO, f"【configure_train】确定aₙᵗ后，立即更新AOI_of_client（公式7）")
        for cid in self.all_client_ids:
            a_n_t = self.current_selected_states[cid]
            prev_aoi = self.aoi_client[cid]
            if a_n_t == 1:
                self.aoi_client[cid] = 0  # 被选中→重置为0
            else:
                self.aoi_client[cid] += 1  # 未被选中→+1
            log(INFO, f"  客户端{cid}：aₙᵗ={a_n_t}, AOI_of_client从{prev_aoi}更新为{self.aoi_client[cid]}")

        # 记录本轮AOI_of_client快照（更新后的值）
        self.aoi_client_per_round.append({
            "round": server_round,
            "aoi_client": self.aoi_client.copy()
        })
        log(INFO, f"【configure_train】已保存轮次{server_round}的AOI_of_client快照")

        # 记录本轮选择状态aₙᵗ
        self.selected_states_per_round.append({
            "round": server_round,
            "selected_states": self.current_selected_states.copy()
        })

        # 构造任务消息
        task_messages = []
        for client_id_str in selected_ids:
            client_id = int(client_id_str)
            task_id = self.client_pending_task[client_id_str]
            task_config = ConfigRecord(config.copy())
            task_config["global_version"] = self.global_version
            task_config["task_id"] = task_id
            task_config["client_id"] = client_id_str

            msg = Message(
                content=RecordDict({"arrays": self.current_arrays, "config": task_config}),
                dst_node_id=client_id,
                message_type="train"
            )
            task_messages.append((client_id, msg))
            log(INFO, f"【configure_train】为客户端{client_id_str}创建任务{task_id}，全局版本v{self.global_version}")

        return task_messages, selected_ids

    def _batch_send_tasks(self, tasks: List[Tuple[int, Message]]) -> None:
        if not tasks:
            return
        with self.queue_lock:
            self.task_queue.extend(tasks)
        task_ids = [msg[1].content["config"]["task_id"] for msg in tasks]
        log(INFO, f"【_batch_send_tasks】已添加{len(tasks)}个任务到队列: {task_ids}")

    def _weighted_average(self, params_list: List[Dict], weights: List[float]) -> Dict:
        aggregated = {}
        for key in params_list[0].keys():
            aggregated[key] = sum(weights[i] * params_list[i][key] for i in range(len(params_list)))
        return aggregated

    def _aggregate_metrics(self, updates: List[Dict]) -> Dict:
        total_examples = sum(u["num_examples"] for u in updates)
        if total_examples == 0:
            return {"train_loss": 0.0, "num_examples": 0}
        avg_loss = sum(u["num_examples"] * u["metrics"]["train_loss"] for u in updates) / total_examples
        return {"train_loss": avg_loss, "num_examples": total_examples}

    def _do_aggregate(self, use_count: int) -> Tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        current_round = self.current_round
        self.current_aggregated_clients = set()
        log(INFO, f"\n===== 【_do_aggregate】开始轮次{current_round}的聚合，计划使用{use_count}个更新 =====")

        with self.queue_lock:
            valid_updates = []
            for update in self.pending_updates:
                version_diff = self.global_version - update["base_version"]
                if version_diff <= self.stale_threshold:
                    valid_updates.append(update)
                    log(INFO, f"【_do_aggregate】任务{update['task_id']}（版本差{version_diff}）有效，加入聚合候选")
                else:
                    log(INFO, f"【_do_aggregate】任务{update['task_id']}（版本差{version_diff}）超过阈值{self.stale_threshold}，过滤")
                    # 失效任务对应的客户端恢复空闲
                    client_id = update["client_id"]
                    with self.state_lock:
                        if self.client_state.get(client_id) == "busy" and self.client_pending_task.get(client_id) == update["task_id"]:
                            self.client_state[client_id] = "idle"
                            self.client_pending_task[client_id] = None
                            log(INFO, f"【_do_aggregate】任务{update['task_id']}失效，客户端{client_id}恢复空闲")

            if len(valid_updates) < use_count:
                log(INFO, f"【_do_aggregate】有效更新{len(valid_updates)}＜需聚合数量{use_count}，跳过本轮聚合")
                self.pending_updates = valid_updates
                return None, None

            # OCSPA聚合集选择策略
            updates_with_d = []
            historical_len = len(self.historical_D)
            for update in valid_updates:
                client_id = str(update["client_id"])
                # 使用服务器模拟的时延
                latency = self.round_client_latency.get(current_round, {}).get(client_id, {})
                T_n_t = latency.get("total", 0.0) if latency else update["metrics"].get("client_total_latency", 0.0)
                delta = self.aoi_client[client_id]
                
                start_idx = max(0, historical_len - delta)
                relevant_D = self.historical_D[start_idx:]
                sum_historical_D = sum(relevant_D)
                
                d_n_t = max(T_n_t - sum_historical_D, 0.0)
                updates_with_d.append((update, d_n_t))

            # 按dₙᵗ升序排序
            updates_with_d.sort(key=lambda x: x[1])
            sorted_valid_updates = [item[0] for item in updates_with_d]

            # 增量选择聚合集M^t
            M_candidates = []
            S_min = float('inf')
            for i in range(min(self.M_max, len(sorted_valid_updates))):
                current_candidates = sorted_valid_updates[:i+1]
                max_d = max([max(item[1], 0) for item in updates_with_d[:i+1]])
                Q_sum = 0.0
                for update in current_candidates:
                    cid = str(update["client_id"])
                    Q_n = self.staleness_queue.get(cid, 0.0)
                    A_n = self.aoi_client.get(cid, 0)
                    delta_n = self.aoi_update.get(cid, 0)
                    b_n = 1 if update in current_candidates else 0
                    term = A_n * b_n + (delta_n + 1) * (1 - b_n) - self.tau_max
                    Q_sum += Q_n * term
                
                S = self.V * max_d + Q_sum
                if S < S_min:
                    S_min = S
                    M_candidates = current_candidates.copy()

            updates_to_use = M_candidates[:self.M_max]

            # 确定bₙᵗ（聚合状态）
            for update in updates_to_use:
                client_id = str(update["client_id"])
                self.current_aggregated_clients.add(client_id)
            log(INFO, f"【_do_aggregate】确定bₙᵗ后，立即更新AOI_of_update（公式8）")

            # 记录bₙᵗ状态
            self.current_aggregate_states = {cid: 0 for cid in self.all_client_ids}
            for cid in self.current_aggregated_clients:
                self.current_aggregate_states[cid] = 1  # 标记为聚合（bₙᵗ=1）

            # 立即更新AOI_of_update（公式8）
            for cid in self.all_client_ids:
                b_n_t = self.current_aggregate_states[cid]
                prev_aoi = self.aoi_update[cid]
                if b_n_t == 1:
                    self.aoi_update[cid] = self.aoi_client[cid]  # 被聚合→重置为当前AOI_of_client
                else:
                    self.aoi_update[cid] += 1  # 未被聚合→+1
                log(INFO, f"  客户端{cid}：bₙᵗ={b_n_t}, AOI_of_update从{prev_aoi}更新为{self.aoi_update[cid]}")

            # 聚合完成：被聚合客户端恢复空闲状态
            for update in updates_to_use:
                client_id = update["client_id"]
                task_id = update["task_id"]
                with self.state_lock:
                    if self.client_state.get(client_id) == "busy" and self.client_pending_task.get(client_id) == task_id:
                        self.client_state[client_id] = "idle"
                        self.client_pending_task[client_id] = None
                        log(INFO, f"【_do_aggregate】客户端{client_id}任务{task_id}聚合完成，恢复空闲状态")

            # 剩余有效更新按排序后顺序保留在队列中
            self.pending_updates = [u for u in sorted_valid_updates if u not in updates_to_use]
            log(INFO, f"【_do_aggregate】聚合后待处理队列剩余{len(self.pending_updates)}个更新")

        # 计算dₙᵗ和D^t
        d_list = []
        for update in updates_to_use:
            client_id = str(update["client_id"])
            latency = self.round_client_latency.get(current_round, {}).get(client_id, {})
            T_n_t = latency.get("total", 0.0) if latency else update["metrics"].get("client_total_latency", 0.0)
            delta = self.aoi_update[client_id]
            
            historical_len = len(self.historical_D)
            start_idx = max(0, historical_len - delta)
            relevant_D = self.historical_D[start_idx:]
            sum_historical_D = sum(relevant_D)
            
            d_n_t = max(T_n_t - sum_historical_D, 0.0)
            d_list.append(d_n_t)
            
            log(INFO, 
                f"【_do_aggregate】客户端{client_id}公式14计算详情：\n"
                f"  Tₙᵗ = {T_n_t:.4f}秒\n"
                f"  Δₙᵗ = {delta}\n"
                f"  ΣD^j = {sum_historical_D:.4f}秒\n"
                f"  dₙᵗ = {d_n_t:.4f}秒"
            )

        D_t = max(d_list) if d_list else 0.0
        self.historical_D.append(D_t)
        log(INFO, f"【_do_aggregate】轮次{current_round}的Dᵗ = {D_t:.4f}秒")

        # 更新轮次时延统计
        if current_round in self.round_latency_stats:
            self.round_latency_stats[current_round]["aggregate_latency"] = D_t
            log(INFO, f"【_do_aggregate】轮次{current_round}时延统计更新: {self.round_latency_stats[current_round]}")

        # 记录AOI_of_update快照
        self.aoi_update_per_round.append({
            "round": current_round,
            "aoi_update": self.aoi_update.copy()
        })

        # 记录本轮聚合状态bₙᵗ
        self.aggregate_states_per_round.append({
            "round": current_round,
            "aggregate_states": self.current_aggregate_states.copy()
        })

        # 按公式（18）更新公平性队列Hₙ(t+1)
        log(INFO, f"【_do_aggregate】开始更新公平性队列Hₙ(t+1)（公式18）")
        for cid in self.all_client_ids:
            H_n_t = self.fairness_queue[cid]
            A_n_t = self.aoi_client[cid]
            a_n_t = self.current_selected_states[cid]
            term = (A_n_t + 1) * (1 - a_n_t)
            new_H = max(H_n_t + term - self.eta_max, 0.0)
            self.fairness_queue[cid] = new_H
            log(INFO, f"  客户端{cid}：Hₙ(t)={H_n_t:.4f} → Hₙ(t+1)={new_H:.4f}")

        # 按公式（20）更新陈旧队列Qₙ(t+1)
        log(INFO, f"【_do_aggregate】开始更新陈旧队列Qₙ(t+1)（公式20）")
        for cid in self.all_client_ids:
            Q_n_t = self.staleness_queue[cid]
            A_n_t = self.aoi_client[cid]
            b_n_t = self.current_aggregate_states[cid]
            delta = self.aoi_update[cid]
            term1 = A_n_t * b_n_t
            term2 = (delta + 1) * (1 - b_n_t)
            new_Q = max(Q_n_t + term1 + term2 - self.tau_max, 0.0)
            self.staleness_queue[cid] = new_Q
            log(INFO, f"  客户端{cid}：Qₙ(t)={Q_n_t:.4f} → Qₙ(t+1)={new_Q:.4f}")

        # 记录队列快照
        self.fairness_queue_per_round.append({
            "round": current_round,
            "fairness_queue": self.fairness_queue.copy()
        })
        self.staleness_queue_per_round.append({
            "round": current_round,
            "staleness_queue": self.staleness_queue.copy()
        })

        # OCSPA模型聚合（使用报价权重）
        # 步骤1：计算所有待聚合客户端的总数据量（文档公式2：pₙ = |Dₙ| / Σ|Dₖ|）
        total_data_size = sum(u["num_examples"] for u in updates_to_use)
        log(INFO, f"  待聚合客户端总数据量：{total_data_size}")

        # 步骤2：计算每个客户端的权重（数据占比 × 陈旧度反比）
        weights = []
        for u in updates_to_use:
            cid = str(u["client_id"])
            # 文档公式2：数据占比 pₙ = 客户端数据量 / 总数据量
            data_ratio = u["num_examples"] / total_data_size if total_data_size > 0 else 1.0 / len(updates_to_use)
            
            # 陈旧度：使用 AOI_of_update（Δₙᵗ），与权重成反比（陈旧度越高，权重越低）
            staleness_aoi = self.aoi_update.get(cid, 1)  # 避免为0，默认1
            staleness_factor = 1.0 / (1.0 + staleness_aoi)  # 归一化，避免分母为0
            
            # 最终权重 = 数据占比 × 陈旧度反比因子
            weight = data_ratio * staleness_factor
            weights.append(weight)
            
            log(INFO, f"  客户端{cid}：数据量={u['num_examples']} → 数据占比={data_ratio:.4f}；"
                    f"AOI_of_update={staleness_aoi} → 陈旧度因子={staleness_factor:.4f}；"
                    f"最终权重={weight:.4f}")

        # 权重归一化（确保总和为1）
        weight_sum = sum(weights)
        if weight_sum > 0:
            weights = [w / weight_sum for w in weights]
        else:
            weights = [1.0 / len(updates_to_use) for _ in updates_to_use]
        log(INFO, f"  归一化后权重：{[round(w, 4) for w in weights]}（总和={sum(weights):.4f}）")

        try:
            params_list = [u["params"].to_torch_state_dict() for u in updates_to_use]
            aggregated_delta = self._weighted_average(params_list, weights)
            log(INFO, f"【_do_aggregate】参数增量聚合完成，参数数量: {len(aggregated_delta)}")
        except Exception as e:
            log(INFO, f"【_do_aggregate】参数增量聚合失败：{e}")
            return None, None

        try:
            old_global_params = self.current_arrays.to_torch_state_dict()
            new_global_params = {
                key: old_global_params[key] + self.learning_rate * aggregated_delta[key]
                for key in old_global_params.keys()
            }
            aggregated_arrays = ArrayRecord(new_global_params)
            log(INFO, f"【_do_aggregate】全局模型更新完成，学习率={self.learning_rate:.4f}")
        except Exception as e:
            log(INFO, f"【_do_aggregate】全局模型迭代更新失败：{e}")
            return None, None

        agg_metrics = self._aggregate_metrics(updates_to_use)
        self.global_version += 1
        self.current_arrays = aggregated_arrays
        self.learning_rate *= self.lr_decay
        log(INFO, f"【_do_aggregate】轮次{current_round}聚合完成：全局版本升级至v{self.global_version}，当前学习率={self.learning_rate:.4f}")

        return aggregated_arrays, MetricRecord(agg_metrics)

    def start(
        self,
        grid: Grid,
        initial_arrays: ArrayRecord,
        num_rounds: int = 3,
        timeout: float = 3600,
        train_config: Optional[ConfigRecord] = None,
        evaluate_config: Optional[ConfigRecord] = None,
        evaluate_fn: Optional[Callable[[int, ArrayRecord], Optional[MetricRecord]]] = None,
    ) -> Result:
        log(INFO, "\n===== 启动异步联邦学习（OCSPA算法） =====")
        self._log_strategy_start_info(num_rounds, initial_arrays, train_config, evaluate_config)
        
        train_config = ConfigRecord() if not train_config else train_config
        evaluate_config = ConfigRecord() if not evaluate_config else evaluate_config
        result = Result()
        t_start = time.time()
        self.current_arrays = initial_arrays
        log(INFO, f"【start】初始模型已加载，开始训练（总轮数={num_rounds}）")

        # 启动工作线程池
        self.executor = ThreadPoolExecutor(max_workers=self.max_workers)
        for _ in range(self.max_workers):
            self.executor.submit(
                worker,
                grid=grid,
                strategy=self,
                stop_event=self.stop_event,
                task_queue=self.task_queue
            )
        log(INFO, f"【start】已启动{self.max_workers}个工作线程")

        # 初始评估
        if evaluate_fn:
            initial_eval = evaluate_fn(0, initial_arrays)
            if initial_eval:
                log(INFO, f"【start】初始评估结果：准确率={initial_eval.get('accuracy', 0):.4f}, 损失={initial_eval.get('loss', 0):.4f}")
                result.evaluate_metrics_serverapp[0] = initial_eval

        # 主训练循环
        for current_round in range(1, num_rounds + 1):
            log(INFO, f"\n===== 【start】开始第{current_round}/{num_rounds}轮 =====")
            
            # 生成训练任务并发送
            train_tasks, selected_ids = self.configure_train(
                current_round, self.current_arrays, train_config, grid
            )
            self._batch_send_tasks(train_tasks)
            log(INFO, f"【start】轮次{current_round}已发送{len(train_tasks)}个训练任务")

            # 等待足够的有效更新
            current_M = self.M_max
            log(INFO, f"【start】等待至少{current_M}个有效更新（当前待聚合队列大小: {len(self.pending_updates)}）")
            while not self.stop_event.is_set():
                with self.queue_lock:
                    valid_count = 0
                    for update in self.pending_updates:
                        if self.global_version - update["base_version"] <= self.stale_threshold:
                            valid_count += 1
                    if valid_count >= current_M:
                        log(INFO, f"【start】已收集{valid_count}个有效更新，满足聚合条件")
                        break
                time.sleep(1.0)

            # 执行聚合
            aggregated_arrays, agg_metrics = self._do_aggregate(current_M)
            if aggregated_arrays:
                result.arrays = aggregated_arrays
                if agg_metrics:
                    result.train_metrics_clientapp[current_round] = agg_metrics
                    log(INFO, f"【start】轮次{current_round}训练指标：平均损失={agg_metrics.get('train_loss', 0):.4f}")

            # 全局评估
            if evaluate_fn:
                eval_result = evaluate_fn(current_round, self.current_arrays)
                if eval_result:
                    log(INFO, f"【start】轮次{current_round}评估结果：准确率={eval_result.get('accuracy', 0):.4f}, 损失={eval_result.get('loss', 0):.4f}")
                    result.evaluate_metrics_serverapp[current_round] = eval_result

        # 训练结束后清理
        self.stop_event.set()
        self.executor.shutdown(wait=True, cancel_futures=False)
        log(INFO, "【start】所有工作线程已正常关闭")

        # 保存所有统计文件
        if self.run_dir:
            # 原有日志保存
            client_latency_path = f"{self.run_dir}/client_latency_log.json"
            with open(client_latency_path, "w", encoding="utf-8") as f:
                json.dump(self.client_latency_log, f, indent=2, ensure_ascii=False)
            
            round_latency_path = f"{self.run_dir}/round_latency_stats.json"
            with open(round_latency_path, "w", encoding="utf-8") as f:
                json.dump(self.round_latency_stats, f, indent=2, ensure_ascii=False)
            
            aoi_client_path = f"{self.run_dir}/aoi_client_per_round.json"
            with open(aoi_client_path, "w", encoding="utf-8") as f:
                json.dump(self.aoi_client_per_round, f, indent=2, ensure_ascii=False)
            
            aoi_update_path = f"{self.run_dir}/aoi_update_per_round.json"
            with open(aoi_update_path, "w", encoding="utf-8") as f:
                json.dump(self.aoi_update_per_round, f, indent=2, ensure_ascii=False)
            
            h_queue_path = f"{self.run_dir}/fairness_queue_per_round.json"
            with open(h_queue_path, "w", encoding="utf-8") as f:
                json.dump(self.fairness_queue_per_round, f, indent=2, ensure_ascii=False)
            
            q_queue_path = f"{self.run_dir}/staleness_queue_per_round.json"
            with open(q_queue_path, "w", encoding="utf-8") as f:
                json.dump(self.staleness_queue_per_round, f, indent=2, ensure_ascii=False)
            
            # OCSPA算法日志保存
            ocspa_log_path = f"{self.run_dir}/ocspa_algorithm_log.json"
            with open(ocspa_log_path, "w", encoding="utf-8") as f:
                json.dump({
                    "round_theta": self.round_theta,
                    "round_client_latency": self.round_client_latency,
                    "round_client_cost": self.round_client_cost,
                    "round_price": self.round_price,
                    "round_selection_priority": self.round_selection_priority
                }, f, indent=2, ensure_ascii=False)
            log(INFO, f"【start】OCSPA算法日志已保存至：{ocspa_log_path}")

        log(INFO, f"\n===== 异步联邦学习完成（OCSPA算法） =====")
        log(INFO, f"总耗时: {time.time() - t_start:.2f}秒")
        log(INFO, f"最终全局模型版本: v{self.global_version}")
        return result