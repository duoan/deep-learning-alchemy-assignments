import argparse
from collections.abc import Iterable

from modal_train import launch_training_jobs
from train import TrainConfig, training_checkpoint_name


def _dedupe_runs(configs: Iterable[TrainConfig]) -> list[TrainConfig]:
    """按完整配置哈希去重并保持定义顺序，避免重复提交相同实验。"""
    seen: set[str] = set()
    unique_runs: list[TrainConfig] = []
    for config in configs:
        key = training_checkpoint_name(config)
        if key in seen:
            continue
        seen.add(key)
        unique_runs.append(config)
    return unique_runs


# ---------------------------------------------------------------------------
# Baseline: 标准 d8 训练配方 (计算量固定: num_train_sequences=600_000, num_epochs=1.0)
# 默认值: lr=0.003, batch_size=64, weight_decay=0.1, warmup_percent=0.01,
#        lr_schedule="linear", beta1=0.9, beta2=0.95, grad_norm=1.0
# ---------------------------------------------------------------------------
BASELINE_RUNS = [
    TrainConfig(),
]


# ---------------------------------------------------------------------------
# Problem 1(a): 单变量对数尺度扫描 (~15 runs; 去重后含基线共 17 个独立实验)
# 目的: 固定其余超参数，沿对数轴单独改变以下四个核心超参数，观察有效范围与损失曲线形态。
# ---------------------------------------------------------------------------
PART_A_RUNS = _dedupe_runs(
    [
        # 1. 学习率 (以默认 0.003 为中心，按 3 倍步长的对数网格扫描)
        *[TrainConfig(learning_rate=lr) for lr in (0.0003, 0.001, 0.003, 0.009, 0.027)],
        # 2. 批大小 (以默认 64 为中心，按 2 倍步长扫描；保持 <= 256 以维持 num_micro_batches=1)
        *[TrainConfig(batch_size=bs) for bs in (16, 32, 64, 128, 256)],
        # 3. 权重衰减 (以默认 0.1 为中心，约 3 倍步长对数网格 + 无衰减 0.0)
        *[TrainConfig(weight_decay=wd) for wd in (0.0, 0.03, 0.1, 0.3, 1.0)],
        # 4. Warmup 比例 (以默认 0.01 为中心，约 3 倍步长对数网格 + 无 warmup 0.0)
        *[
            TrainConfig(warmup_percent=warmup)
            for warmup in (0.0, 0.003, 0.01, 0.03, 0.1)
        ],
    ]
)


# ---------------------------------------------------------------------------
# Problem 1(b): 成对超参数协同扫描 (20 个新增独立实验)
# 目的: 识别 (warmup, batch_size, learning_rate, weight_decay) 之间的耦合关系，
#      理解为什么改变一个超参数时往往需要协同调整另一个。
# ---------------------------------------------------------------------------
PART_B_RUNS = _dedupe_runs(
    [
        # 1. batch_size × learning_rate: 验证大/小 batch 下最优 LR 的缩放规律 (覆盖讲义 p.6 示例网格)
        *[
            TrainConfig(batch_size=bs, learning_rate=lr)
            for bs in (16, 64, 128, 256)
            for lr in (0.001, 0.003, 0.009)
        ],
        # 2. learning_rate × weight_decay: 验证有效步长 / 正则化强度与 LR 的耦合
        *[
            TrainConfig(learning_rate=lr, weight_decay=wd)
            for lr in (0.001, 0.003, 0.009)
            for wd in (0.03, 0.1, 0.3, 1.0)
        ],
        # 3. learning_rate × warmup_percent: 观察高 LR 是否需要更长 warmup 来稳定早期训练
        *[
            TrainConfig(learning_rate=lr, warmup_percent=warmup)
            for lr in (0.003, 0.009, 0.027)
            for warmup in (0.0, 0.01, 0.1)
        ],
        # 4. batch_size × weight_decay: 检验不同梯度噪声尺度下正则化强度的交互
        *[
            TrainConfig(batch_size=bs, weight_decay=wd)
            for bs in (16, 256)
            for wd in (0.03, 0.3)
        ],
    ]
)


# ---------------------------------------------------------------------------
# Problem 1(c): 学习率调度器与其他优化器超参数交互 (18 个新增独立实验，目标 15–20 runs)
# 目的: 探索 lr_schedule 与 learning_rate / warmup / weight_decay 的交互，
#      并补充测试 beta1、beta2、grad_norm 等其他优化器关键超参数。
# ---------------------------------------------------------------------------
PART_C_RUNS = _dedupe_runs(
    [
        # 1. lr_schedule × learning_rate: 对比 cos、constant、wsd0.2 与默认 linear 的差异
        *[
            TrainConfig(lr_schedule=schedule, learning_rate=lr)
            for schedule in ("cos", "constant", "wsd0.2")
            for lr in (0.001, 0.003, 0.009)
        ],
        # 2. WSD 调度器与 warmup / weight_decay 的交互 (stable 阶段对早期稳定性和衰减的敏感度)
        TrainConfig(lr_schedule="wsd0.2", warmup_percent=0.0),
        TrainConfig(lr_schedule="wsd0.2", warmup_percent=0.1),
        TrainConfig(lr_schedule="wsd0.2", weight_decay=0.3),
        # 3. 其他优化器超参数: AdamW 的 beta1 (动量)、beta2 (二阶矩平滑) 与梯度裁剪 grad_norm
        TrainConfig(beta1=0.8),
        TrainConfig(beta1=0.95),
        TrainConfig(beta2=0.99),
        TrainConfig(beta2=0.999),
        TrainConfig(grad_norm=0.5),
        TrainConfig(grad_norm=None),
    ]
)


# 汇总所有去重后的实验配置 (共 55 个独立运行)
RUNS = _dedupe_runs([*BASELINE_RUNS, *PART_A_RUNS, *PART_B_RUNS, *PART_C_RUNS])

RUN_GROUPS: dict[str, list[TrainConfig]] = {
    "all": RUNS,
    "baseline": BASELINE_RUNS,
    "a": PART_A_RUNS,
    "b": PART_B_RUNS,
    "c": PART_C_RUNS,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the hyperparameter experiments.")
    parser.add_argument(
        "--local", action="store_true", help="Train sequentially on local CUDA."
    )
    parser.add_argument(
        "--part",
        choices=("all", "baseline", "a", "b", "c"),
        default="all",
        help="Select a subset of Problem 1 runs to launch.",
    )
    args = parser.parse_args()
    launch_training_jobs(RUN_GROUPS[args.part], local=args.local)


if __name__ == "__main__":
    main()
