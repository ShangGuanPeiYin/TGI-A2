# TGI-A2 · 四足机器人楼梯往返控制

## 任务目标

让宇树 A2 用同一套策略走上 40 级无踢面楼梯，在顶台前行 3 米并停稳，再保持朝向倒退下原梯，离梯后继续倒走 3 米。目标台阶高、深均为 20 厘米。评估同时检查路线完成情况、换足和承重滑移，避免把单向登顶当作往返成功。

**当前问题是首级承重后的连续换足。** 已用 SoftLeg 第 3000 轮检查点 `model_3000.pt` 的 EMA 策略完成两组 MjLab 仿真回放。逐拍核对速度指令、机身位移、足端承重与残差后发现，一只前足已在首级承重，机器人却未能继续换步。后续要验证另一只前足和后足能否跟进，推动机身越过首级。

SoftLeg 是本地实验版本，训练时对腿部接触施加软惩罚，并加入顶台倒退练习。回放从楼下起步，保留腿部碰撞和钻板终止条件。复现需配套的本地任务代码与检查点，仓库默认课程的台阶组合不同。

## 技术路线

SuperMimic + TGI 从两份检查点分别迁移步态和动力学。下图区分当前短梯诊断与最终的 40 级往返验收。

```text
                           双源迁移（已完成）
                                    │
                  ┌─────────────────┴─────────────────┐
                  ↓                                   ↓
         V5 步态策略与落点头              V6 TGI 冲量模型与价值参数
                  └─────────────────┬─────────────────┘
                                    ↓
                   预热世界模型，冻结策略校准价值网络
                                    │
                                    ↓
                    SoftLeg 短训与课程检查（已完成）
                                    │
                                    ↓
                冻结 EMA 策略，回放首级附近停滞（已完成）
                                    │
                  ┌─────────────────┴─────────────────┐
                  ↓                                   ↓
     15 cm 高、26 cm 深，共 2 级         17 cm 高、24 cm 深，共 3 级
                  └─────────────────┬─────────────────┘
                                    ↓
                 对齐速度指令、足端承重、残差及终止时刻
                                    │
                                    ↓
                    两组回放视频与停滞分析（已完成）
                                    │
                                    ↓
                  连续换足与原梯往返策略开发（进行中）
                                    │
                                    ↓
                     20 cm 原梯往返独立验收（计划）
               三个训练种子、四种速度组合，分条件测试扰动
                                    │
                                    ↓
                交付往返策略检查点与分组评估报告（计划）
```

训练入口与续训方式见 [A2 原梯往返](#a2-原梯往返)。仓库也保留 A2 复杂地形任务和 Go2 速度跟踪基线。

## Go2 速度跟踪基线

基于 **MjLab** 的四足机器人运动控制项目，面向 **Unitree Go2**，支持平地与粗糙地形的速度跟踪、策略训练、可视化播放和策略导出。

提供 SuperMimic 盲速度跟踪任务，使用混合专家历史策略与可微世界模型。

| 算法 | 平地任务 | 粗糙地形任务 |
| --- | --- | --- |
| SuperMimic | `Unitree-Go2-SuperMimic-Flat` | `Unitree-Go2-SuperMimic-Rough` |


## A2 原梯往返

`Unitree-A2-Stairs-RoundTrip` 使用同一策略正向走近、上楼、顶台前行 3 m、停稳，再保持朝向倒退下原梯，离梯后继续倒走 3 m。目标地形为 40 级无踢面楼梯，高和深均为 20 cm。该任务仍处于实验阶段。

使用 SuperMimic + TGI。将 `A2_V5_SOURCE` 指向本地 V5 检查点，迁移冻结 ETH 基座、五帧 259 维历史策略、归一化与落点头，复制策略初始化 EMA。将 `A2_TGI_SOURCE` 指向本地 V6 TGI 检查点，迁移冲量世界模型、兼容的价值网络参数和倒退控制参数。前 100 轮预热模型，随后 100 轮冻结策略校准价值。每 250 轮保存，默认每 500 轮检查课程。

```bash
python tools/a2_screen_gait.py "$FLAT_REPORT" "$A2_V5_SOURCE" --dynamics-source "$A2_TGI_SOURCE" \
  --device "$DEVICE" --verify-migration --lanes 8 --seed 463923
python tools/a2_screen_gait.py "$STAIR_REPORT" "$A2_V5_SOURCE" --dynamics-source "$A2_TGI_SOURCE" \
  --device "$DEVICE" --verify-migration --lanes 8 --seed 463923 --stairs-speed 0.25
python tests/test_a2_roundtrip_training_run.py --algorithm supermimic_tgi --device "$DEVICE" \
  --source "$A2_V5_SOURCE" --dynamics-source "$A2_TGI_SOURCE" \
  --num-envs "$N" --seed "$SEED" --max-iterations "$ITERATIONS" --output "$NEW_DIR"
python scripts/evaluate_a2_roundtrip.py "$CKPT_A" "$CKPT_B" "$CKPT_C" \
  --device "$DEVICE" --condition clean --output "$REPORT"
```

报告和训练目录分别使用新路径。保留 V6 单源迁移时，仅传 `--source "$A2_TGI_SOURCE"`。往返续训将两个来源参数替换为 `--resume "$ROUNDTRIP_CKPT"`，指定同种子、同环境数的版本三往返检查点，轮数为本次往返任务累计上限。原 254 维检查点不兼容。可选 `--practice` 仅在训练中复用本行同地形已经到达的承重状态。课程检查、终验使用 EMA，始终从底部平地开始。

平地检查同时验证双向真实换足和承重滑移。楼梯档检查保留独立平地行，当前档整体与最难子组分别判定。终验需要同一算法的三个独立训练种子，按四种速度组合各测 64 回合。可单独选择 `noisy`、`lost_scan`、`offset` 或 `low_friction`。

## A2 点足复杂地形

`Unitree-A2-SuperMimic-Course` 使用 A2 的物理模型、双雷达高程图和四足落点预测器，从平地进阶至崎岖地和无踢面楼梯。下列命令在仓库根目录运行。

```bash
python scripts/train.py Unitree-A2-SuperMimic-Course --device cuda:0 --num-envs 8096
python scripts/evaluate_a2.py <A2检查点路径> --device cuda:0
```

验收命令固定速度指令，分别报告平地、粗糙面及六种尺寸楼梯的完成率、跌倒数、速度误差和沿路线位移。

### A2 TGI 续训与验收

TGI 使用 V6 正向上楼、倒退下楼课程。世界模型分别监督整拍冲量、末子步足端接触与足力、整拍非足碰撞峰值。25 行课程覆盖 4–20 cm 的 22 个目标布局，保留额外 22 cm 课程。SGS 按单回合步态和姿态计算采样权重。迁移旧版逐级成功窗口时只清空不兼容的短期记录。

在项目环境中使用已有 TGI 检查点及同目录的任务快照。以下命令分别运行 CPU 检查、独立迁移探针和 20 cm 连续 40 级双向回放。运行探针时需指定尚不存在的目录，并设置仓库根目录和 tests 为 Python 搜索路径。

```bash
bash scripts/check.sh cpu
PYTHONPATH=.:tests python tests/test_a2_tgi_training_run.py "$CHECKPOINT" "$TASK_CONFIG" "$NEW_PROBE_DIR"
python scripts/evaluate_a2_v6.py "$CHECKPOINT" --mode gate --targets 13 13 --device cuda:0 --seed 12000 --output "$REPORT"
```

可用 `noisy` 或 `lost_scan` 替换 `gate` 检查观测噪声或 1.4 秒时单帧漏扫。完整 `final` 验收按档位、方向和速度分别检查受控到达、对角步态、碰腿及前腿姿态。训练回放采样量不能替代独立验收。

## 🚀 快速开始

环境要求：Linux x86_64、Python 3.11；GPU 训练使用兼容 CUDA 13.0 的 NVIDIA 驱动。以下命令均在仓库根目录执行。

```bash
bash setup.sh --torch-backend cu130
export PATH="$HOME/.local/bin:$PATH"
uv run --no-sync python -B tools/check_install.py --device cuda
```

安装脚本会准备 uv、Python 和项目虚拟环境。CPU 安装与更多选项见 [安装指南](docs/setup.md)；日常运行保留 `--no-sync`，沿用已安装的后端。

## 🧠 训练

```bash
# SuperMimic：平地盲速度跟踪
uv run --no-sync python scripts/train.py Unitree-Go2-SuperMimic-Flat \
  --device cuda:0 --num-envs 64 --max-iterations 1000
```

粗糙地形使用表中对应的 `Rough` 任务。环境数与训练轮数按资源和实验目标调整；SuperMimic 至少使用 2 个并行环境，其他训练预算见 [任务指南](docs/go2_supermimic.md)。

默认产物目录：

- **SuperMimic**：`logs/supermimic/go2_supermimic/<运行标识>/`

训练只保存检查点；需要部署文件时，独立导出 TorchScript、ONNX 和元数据：

```bash
uv run --no-sync python scripts/export.py '<实验目录>/model_1000.pt' '<导出目录>'
```

导出时需保留检查点同目录的 `task_config.json`。

## 📊 当前模型实测

当前保存的 [10000 轮模型](model/2026-12-08_13-26-54_665815/model_10000.pt) 于 2026-12-08 使用单张 RTX 4090 训练，任务为 `Unitree-Go2-SuperMimic-Rough`，4096 个并行环境，seed=0，共采集 1.024 亿条真实训练转移（不含预填）。末段指第 9501–10000 轮，对应日志中 9510–10000 的 50 个窗口。

| 指标 | 结果 | 统计口径 |
| --- | ---: | --- |
| 训练入口总耗时 | **25 分 52.7 秒** | 含初始化、预填、编译、训练、日志与保存；不含解释器启动 |
| 初始化 / 预填 / 首轮耗时 | 6.95 / 35.18 / 279.16 秒 | 首轮包含编译与 CUDA Graph 捕获，未单独拆分其耗时 |
| 末段平均单轮耗时 | **124.69 毫秒** | 完整窗口墙钟，含同步、护栏与日志 |
| 真实训练转移吞吐 | 全程 6.60 万 / 末段 8.21 万条/秒 | 全程以入口总耗时为分母；均不含预填转移 |
| 末段阶段耗时 | 采集 57.54 / 世界模型 24.00 / 策略与价值更新 41.89 毫秒/轮 | 阶段计时，不包含全部窗口开销 |
| 末段平均地形等级 ↑ | **3.43** | 课程等级范围 0–5 |
| 末段平面线速度跟踪 RMSE ↓ | **0.354 m/s** | `sqrt(mean(task/tracking_linear_mse))`，包含 x、y 两轴误差平方和 |
| 末段偏航角速度跟踪 RMSE ↓ | **0.248 rad/s** | `sqrt(mean(task/tracking_angular_mse))` |
| 末段回合失败率 ↓ | **0.51%** | 36 次失败 /（36 次失败 + 7015 次超时结束） |
| 全程非有限数值 / 跳过更新 | **均为 0** | 世界模型 5 万次、策略 1 万次、价值网络 20 万次更新全部完成 |

首轮与预填合计占总耗时约 20.2%，末段阶段计时中采集耗时最多。第 4510–5000 轮与末段相比，线速度 RMSE 为 0.356→0.354 m/s、偏航 RMSE 为 0.258→0.248 rad/s，平均地形等级为 3.38→3.43，后半程这些训练指标的改善幅度较小。效果数据包含训练探索噪声、域随机化与地形课程；本表未进行确定性策略的独立评估，超时结束也不代表跟踪任务成功。

数据来源：[计时汇总](model/2026-12-08_13-26-54_665815/timing_summary.json)、[训练事件](model/2026-12-08_13-26-54_665815/events.out.tfevents.1796707621.XN-4090-GPU2.1249931.0)、[运行配置](model/2026-12-08_13-26-54_665815/params/run.yaml)。

## 🎮 策略播放

将检查点路径替换为实际文件，并选择与训练一致的任务：

```bash
# 播放 SuperMimic 策略
uv run --no-sync python scripts/play.py Unitree-Go2-SuperMimic-Flat \
  --checkpoint-file '<实验目录>/model_1000.pt' --num-envs 1
```

查看器默认自动选择 MuJoCo 窗口或 Viser 浏览器界面，也可通过 `--viewer native` / `--viewer viser` 指定。添加 `--video True` 可将录像保存到实验目录的 `videos/play/`。

没有检查点时，可用 `--agent zero --num-envs 1` 查看环境。SuperMimic 播放需要保留检查点同目录的 `task_config.json`。完整参数可在训练或播放命令后添加 `--help` 查看。

## 项目结构

```text
src/tasks/   # 任务环境、奖励与课程
src/config/  # 机器人与任务配置
src/assets/  # 机器人模型与场景资源
agents/      # SuperMimic 算法
scripts/     # 训练、播放与导出入口
tools/       # 训练环境安装与检查
docs/        # 安装与任务用法
```

## 文档与许可

- [SuperMimic 任务指南](docs/go2_supermimic.md)：配置、续训、评估与导出。
- [算法说明](agents/README.md)：算法组件、接口与来源。
- [Go2 配置](src/config/go2/)：机器人、控制与任务参数。

项目采用 [MIT 许可](LICENSE)；引入的算法与机器人资产遵循各自目录中的许可及来源说明。
