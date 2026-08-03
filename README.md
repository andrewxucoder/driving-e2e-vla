# driving-e2e-vla

面向导航条件化端到端驾驶 VLA（Vision-Language-Action）轻量级研究框架。项目同时保留两条相互独立的实验路径：

- **轻量合成路径**：统一 `DrivingSample` 契约、latent-reasoning Transformer、三类动作头、安全检查与可交互闭环代理；无需外部数据即可运行。
- **真实数据路径**：从预处理后的 nuPlan / NAVSIM 缓存读取 ego、历史、模板化导航指令和可选视觉特征，以 AutoVLA 风格自回归模型生成离散 action token 轨迹。

> 本项目不是完整自动驾驶系统。它不包含地图拓扑规划、官方 NAVSIM/nuPlan 闭环仿真、量产控制栈或经验证的安全保证。

## 功能概览

- 导航指令条件化：`follow_lane`、转向、变道、出口和减速等高层命令。
- 三类动作表示：轨迹回归、flow matching、离散 action token。
- AutoVLA 风格自回归策略：next-token SFT、结构化 maneuver reasoning、GRPO RFT。
- 可选视觉特征：冻结 DINOv2 或 Qwen3-VL 编码的前视相机 token。
- 评估：ADE/FDE、command-following、合成闭环代理和 NAVSIM 日志离线 PDM proxy。
- 确定性轨迹检查：碰撞距离、横向越界和步长异常检测，以及保守 fallback 原型。

## 架构

```text
轻量合成路径
ego + history + agents + route + nav command
                    │
                    ▼
       early-fusion context tokens
                    │
                    ▼
     latent-reasoning Transformer
                    │
         ┌──────────┼──────────┐
         ▼          ▼          ▼
    regression     flow    action token
         └──────────┼──────────┘
                    ▼
          trajectory checks / fallback
                    ▼
       synthetic reactive environment

真实数据路径
ego + history + instruction + command + optional visual token
                    │
                    ▼
         AutoVLA-style causal decoder
                    │
          optional maneuver tokens
                    │
                    ▼
       autoregressive action tokens → trajectory
```

## 快速开始

要求 Python 3.10+。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 无外部数据：训练三类动作头并运行评估/安全检查
python scripts/demo.py --device cpu --epochs 12

# 测试与静态检查
pytest -q
ruff check src tests scripts
```

当前测试基线为 **37 passed**。

## 真实数据实验

真实数据、模型权重、预处理缓存和训练 checkpoint **不随仓库发布**。以下结果均依赖本地准备的数据；`data/` 已从 Git 提交中排除。

### nuPlan 自回归 SFT

`NuPlanRealDataset` 期望缓存目录包含 `train.pt` 和 `val.pt`。每个样本包含 ego state、历史轨迹、未来轨迹、4-way command 和模板化 instruction。当前仓库提供加载、训练和评估代码，不提供原始 nuPlan 到该缓存格式的完整构建器。

```bash
python scripts/train_autovla_nuplan.py \
  --data-dir /path/to/nuplan_cache \
  --device cpu --epochs 4
```

结构化 maneuver reasoning 消融：

```bash
python scripts/train_autovla_reasoning.py \
  --data-dir /path/to/nuplan_cache \
  --device cpu --epochs 4
```

同一模型上的 SFT → GRPO RFT：

```bash
python scripts/rft_autovla_nuplan.py \
  --data-dir /path/to/nuplan_cache \
  --device cpu --epochs 4 --rft-iters 60
```

nuPlan 路径没有 logged agents，因此该命令中的 GRPO reward 使用轨迹精度和 jerk；碰撞项只在含 agent 轨迹的 NAVSIM batch 中启用。

### NAVSIM 视觉缓存与消融

安装视觉依赖：

```bash
pip install -e ".[vision]"
```

构建 DINOv2 缓存：

```bash
python scripts/build_navsim_cache.py \
  --data-root /path/to/navsim/dataset \
  --model /path/to/dinov2-base \
  --out-dir data/navsim \
  --encoder dinov2 --split mini --per-log 60 --device mps
```

也可把 `--encoder` 改为 `qwen3vl`，并通过 `--model` 指定本地 Qwen3-VL 模型目录或 Hugging Face model id。

运行有/无视觉受控消融：

```bash
python scripts/train_navsim_vision.py \
  --data-dir data/navsim --device mps --epochs 10
```

### NAVSIM 日志离线 PDM proxy

```bash
python scripts/navsim_pdm_eval.py \
  --data-dir data/navsim --device mps --epochs 10 --rft-iters 60
```

该评估固定回放 logged-agent 轨迹，并近似计算 NC、TTC、ego progress 和 comfort。它：

- 不是 reactive closed-loop simulator；
- 不是官方 NAVSIM PDMS；
- 不包含依赖地图栅格的 DAC/DDC；
- 不能与 NAVSIM leaderboard 数字横向比较。

## 参考实验结果

下表是本地历史单次运行的参考值，不是 CI benchmark。真实数据缓存和 checkpoint 未发布，结果也尚未完成多 seed 统计。

| 实验 | 设置 | 结果 |
| --- | --- | --- |
| nuPlan SFT | 90k train / 10k val，4 epoch | ADE 1.26 m，FDE 2.72 m |
| maneuver reasoning | zero reasoning → structured reasoning | ADE 1.420 → 1.325；maneuver acc 0.822 |
| nuPlan GRPO | SFT → RFT | ADE 1.420 → 1.359；jerk 0.006 → 0.001 |
| NAVSIM DINOv2 消融 | 无视觉 → 有视觉 | ADE 1.28 → 1.33 |
| NAVSIM Qwen3-VL 消融 | 无视觉 → 有视觉（较小数据规模） | ADE 1.59 → 1.67 |
| NAVSIM 离线回放 | SFT → RFT | PDM proxy 0.891 → 0.895 |

视觉实验呈现一致的负结果：训练 CE 下降但验证 ADE 上升。当前证据更支持 NAVSIM mini 场景规模下的视觉分支过拟合，不能据此声称视觉提高了规划精度。

合成数据上的动作头对比仅用于验证实现和受控消融，不作为真实驾驶性能指标：

| 动作头 | ADE ↓ | FDE ↓ | command-following ↑ |
| --- | --- | --- | --- |
| regression | 1.20 | 2.23 | 85.2% |
| flow matching | 1.54 | 2.96 | 84.4% |
| action token | 1.39 | 2.33 | 87.1% |

## 关键实现

### Action token

真实数据路径先把未来轨迹差分成逐步 `(dx, dy)`，再量化到二维网格。SFT 使用 teacher forcing 的 next-token 交叉熵；推理时自回归生成 token，并通过网格中心和累积和还原轨迹。

### Structured reasoning

“慢思考”不是自由文本 CoT。它是在 action token 之前生成的结构化 maneuver token，由纵向类别和横向类别组成，与动作共享同一个因果解码器。

### GRPO RFT

每个场景采样一组候选 action-token 轨迹，使用组内标准化 advantage 更新策略，并以冻结的 SFT 策略作为 KL anchor。reward 中的可用项取决于 batch：nuPlan 使用 ADE/jerk；包含 logged agents 的 NAVSIM batch可增加碰撞 proxy。

### 合成闭环环境

`ReactiveDrivingEnv` 每个控制步只执行预测轨迹的第一个 waypoint，然后重新规划。环境内部用 world-frame 绝对速度推进 agent，对外观测再转换为 ego-frame 相对位置和相对速度。该环境是轻量研究代理，不是 nuPlan/NAVSIM 官方仿真器。

## 项目结构

```text
src/driving_e2e_vla/
├── config.py                 # 配置与实验超参数
├── data/                     # 合成数据、真实缓存 loader、数据契约
├── models/                   # context encoder、backbone、动作头、AutoVLA 模型
├── training/                 # SFT、合成闭环 RL、AutoVLA GRPO
├── evaluation/               # ADE/FDE、闭环代理、离线 PDM proxy
├── safety/                   # 确定性轨迹检查与 fallback
├── tokenizers/               # 导航命令和动作表示相关工具
└── policy.py                 # 模型推理与安全检查封装

scripts/                      # 训练、评估和 NAVSIM 缓存脚本
tests/                        # 37 项测试
docs/CODE_AND_ALGORITHM_GUIDE.md
```

更详细的代码和算法说明见 [docs/CODE_AND_ALGORITHM_GUIDE.md](docs/CODE_AND_ALGORITHM_GUIDE.md)。

## 已知限制与 Roadmap

- [ ] 发布可复现的数据缓存构建说明、配置和多 seed 结果。
- [ ] 接入官方 NAVSIM/nuPlan reactive simulator，并使用官方指标评估。
- [ ] 补齐安全 fallback 的二次验证以及更完整的动力学/可行驶域检查。
- [ ] 从单帧前视扩展到多摄、多帧，并加入辅助感知监督。
- [ ] 评估 decoder-only VLM-as-policy、LoRA 和 action-token 扩词表方案。
- [ ] 分析自回归解码延迟，并探索 preference alignment。
