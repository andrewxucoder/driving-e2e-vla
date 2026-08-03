# driving-e2e-vla 代码说明与算法原理

本文档面向快速理解、复现和扩展 `driving-e2e-vla` 项目，说明主要能力与代码实现的对应关系：

> 导航条件化端到端驾驶 VLA：将视觉特征、导航指令与 ego state 统一编码为 planning tokens，经单一自回归模型生成 action-token 轨迹；打通 SFT 模仿与 KL 约束的强化对齐，并在 benchmark 上评估开环轨迹质量与路线遵循。

当前项目是一个研究原型，不是量产级自动驾驶系统。它的价值在于用较小代码量打通一条完整链路：

```text
数据样本
  -> 导航指令 / ego state / history / agents / 可选视觉特征
  -> VLA 条件编码
  -> latent reasoning 主干
  -> trajectory head 或 AutoVLA action-token decoder
  -> SFT 训练
  -> 开环评估 ADE/FDE/command-following
  -> safety guardian
  -> reactive closed-loop / RL alignment
```

## 1. 项目目标

### 1.1 要解决的问题

传统驾驶规划常把感知、预测、规划、控制拆成多个模块。本项目探索更端到端的局部规划形式：

```text
observation + navigation command -> future trajectory
```

其中：

- observation 可以包含 ego state、历史轨迹、周围 agent、视觉特征。
- navigation command 是轻量高层指令，如保持车道、左转、右转、变道、减速。
- action 是未来若干步轨迹，可以是连续坐标，也可以被离散成 action tokens。

项目强调的是局部、视距内的端到端策略，不覆盖超视距拓扑规划、HD map 对齐、完整闭环仿真和量产控制。

### 1.2 能力与代码对应关系

| 能力点 | 代码位置 | 说明 |
| --- | --- | --- |
| 视觉特征、导航指令与 ego state 早融合 | `models/autovla.py`, `models/encoders.py` | AutoVLA 路径支持 instruction/command/ego/history/vision token；合成 VLA 路径支持 ego/history/route/nav/agents |
| action-token 轨迹生成 | `models/autovla.py`, `models/heads/action_token.py` | 真实数据路径使用自回归 action token；合成路径提供并行 action-token head |
| SFT 模仿学习 | `training/sft.py`, `training/autovla_sft.py` | 对 expert future trajectory 做监督学习 |
| KL 约束强化对齐 / RFT-style alignment | `training/rl.py` | REINFORCE + frozen SFT anchor KL + entropy bonus |
| 开环轨迹质量评估 | `evaluation/metrics.py`, `evaluation/autovla_eval.py` | ADE/FDE、command-following |
| 闭环安全与路线遵循 | `envs/reactive_env.py`, `evaluation/closed_loop.py` | reactive rollout、collision、progress、command alignment |
| 确定性安全兜底 | `safety/guardian.py`, `policy.py` | 对模型输出做碰撞、off-road、overspeed 检查 |

## 2. 代码目录总览

```text
src/driving_e2e_vla/
  config.py
  data/
    sample.py
    synthetic.py
    nuplan_real.py
    navsim_real.py
    nuplan_adapter.py
  tokenizers/
    nav_command.py
  models/
    encoders.py
    backbone.py
    vla.py
    autovla.py
    heads/
      regression.py
      flow.py
      action_token.py
  training/
    sft.py
    autovla_sft.py
    rl.py
  evaluation/
    metrics.py
    autovla_eval.py
    closed_loop.py
  safety/
    guardian.py
  envs/
    reactive_env.py
  policy.py

scripts/
  demo.py
  train_sft.py
  train_rl.py
  train_autovla_nuplan.py
  build_navsim_cache.py
  train_navsim_vision.py

tests/
  test_data.py
  test_models.py
  test_heads.py
  test_autovla.py
  test_navsim_vision.py
  test_training_eval.py
  test_rl.py
  test_safety_policy.py
```

## 3. 配置系统

核心配置在 `src/driving_e2e_vla/config.py`。

### 3.1 `VLAConfig`

用于合成数据和通用 VLA 主干：

- `state_dim=5`：ego kinematics。
- `agent_dim=6`：周围 agent，格式为 ego-frame 相对量 `dx, dy, dvx, dvy, sin(relative_h), cos(relative_h)`。
- `hist_len=4`：短历史。
- `num_nav_commands=7`：高层导航指令数量。
- `horizon=8`：预测未来 8 步。
- `traj_dim=3`：每步轨迹为 `(x, y, psi)`。
- `head_type`：可选 `regression`, `flow`, `action_token`。
- `collision_radius`, `max_abs_lateral`, `max_step_speed`：安全检查阈值。
- `rl_*`, `rw_*`：闭环 RL 训练超参和 reward 权重。

这一路径适合快速对比三类动作表示，也适合在 CPU/MPS 上分钟级跑完整链路。

### 3.2 `AutoVLAConfig`

用于真实 nuPlan / NAVSIM cache 上的 AutoVLA 风格模型：

- `state_dim=5`：ego state。
- `hist_len=10`, `hist_dim=2`：历史轨迹。
- `horizon=30`：nuPlan 默认 30 步。
- `traj_dim=2`：真实数据路径只预测 `(x, y)`。
- `num_commands=4`：真实 cache 的 4 类 command。
- `instr_len=16`：自然语言 instruction 的最大 token 数。
- `vx`, `vy`, `dx_range`, `dy_range`：action-token 网格。
- `use_vision`, `vis_dim`, `vis_dropout`, `vis_bottleneck`：NAVSIM 视觉 token 配置。

这一路径实现“单一自回归模型生成 action-token 轨迹”。

## 4. 数据层

### 4.1 统一数据契约：`DrivingSample`

文件：`src/driving_e2e_vla/data/sample.py`

`DrivingSample` 是合成数据和通用 VLA 模型之间的统一协议：

```text
ego_state    [state_dim]
history      [hist_len, state_dim]
agents       [num_agents, agent_dim]
agents_mask  [num_agents]
nav_command  int
route_intent [route_intent_dim]
future_traj  [horizon, traj_dim]
```

其中 `agents[..., :2]` 是相对位置，`agents[..., 2:4]` 是相对自车速度，均在当前 ego frame；后两维编码相对朝向。`ReactiveDrivingEnv.reset()` 会先把 agent 相对速度转换为内部 world-frame 绝对速度，推进后再减去当前 ego 速度并旋回新的 ego frame，避免把 `dvx/dvy` 直接当作全局速度。

`collate(samples)` 会把样本列表堆叠成 batch dict：

```text
{
  "ego_state": ...,
  "history": ...,
  "agents": ...,
  "agents_mask": ...,
  "nav_command": ...,
  "route_intent": ...,
  "future_traj": ...
}
```

所有通用模型、训练和评估模块都基于这个 dict 工作。

### 4.2 合成数据：`SyntheticDrivingDataset`

文件：`src/driving_e2e_vla/data/synthetic.py`

合成数据的作用是让项目零外部数据也能跑完整流程。它不是 leaderboard 数据，而是用于验证：

- command 是否能控制轨迹形状。
- 三类 action head 是否能公平比较。
- safety guardian 和 reactive rollout 是否能打通。

生成逻辑：

1. 随机采样导航命令 `cmd`。
2. 随机采样 ego speed。
3. 根据命令生成未来轨迹：
   - `FOLLOW_LANE`：沿 x 方向直行。
   - `TURN_LEFT` / `TURN_RIGHT`：按固定 yaw rate 积分得到弯曲轨迹。
   - `LANE_CHANGE_LEFT` / `LANE_CHANGE_RIGHT`：用 smoothstep 生成平滑横向位移。
   - `TAKE_EXIT`：近似为向右合流并轻微减速。
   - `DECELERATE`：前向速度递减。
4. 添加小噪声，避免模型只记忆确定性模板。
5. 随机生成周围 agents。
6. 生成 route intent 作为轻量方向提示。

核心思想：

```text
nav command + ego speed -> future trajectory
```

这让 command-following 指标有意义，因为 GT 轨迹确实由 command 决定。

### 4.3 导航指令词表

文件：`src/driving_e2e_vla/tokenizers/nav_command.py`

`NavCommand` 定义 7 类高层局部导航命令：

```text
FOLLOW_LANE
TURN_LEFT
TURN_RIGHT
LANE_CHANGE_LEFT
LANE_CHANGE_RIGHT
TAKE_EXIT
DECELERATE
```

`expected_lateral_sign()` 给每类命令定义期望横向方向：

- 左转、左变道：`+1`
- 右转、右变道、出口：`-1`
- 保持车道、减速：`0`

该函数用于合成轨迹生成和 command-following 评估。

### 4.4 真实 nuPlan cache：`NuPlanRealDataset`

文件：`src/driving_e2e_vla/data/nuplan_real.py`

该模块加载预处理好的真实 nuPlan cache：

```text
train.pt
val.pt
```

每个样本包含：

```text
ego_state
history
instruction
command_id
future
```

加载后会：

1. 构建 instruction word vocab。
2. 把自然语言 instruction 编码成固定长度 `instruction_ids`。
3. 输出 AutoVLA 模型需要的 dict：

```text
{
  "ego_state": [B, 5],
  "history": [B, hist_len, hist_dim],
  "instruction_ids": [B, instr_len],
  "command_id": [B],
  "future": [B, horizon, 2]
}
```

### 4.5 真实 NAVSIM 视觉 cache：`NavsimRealDataset`

文件：`src/driving_e2e_vla/data/navsim_real.py`

NAVSIM cache 在 nuPlan 字段基础上增加：

```text
vis_feat: frozen DINOv2 CAM_F0 feature
```

输出 dict 比 nuPlan 多一个字段：

```text
"vis_feat": [B, vis_dim]
```

模型只有在 `cfg.use_vision=True` 时才会使用视觉 token。这样可以在完全相同数据和 seed 下做受控消融：

```text
state + command
state + command + vision token
```

### 4.6 NAVSIM cache 构建脚本

文件：`scripts/build_navsim_cache.py`

流程：

1. 读取 NAVSIM/OpenScene log。
2. 从 ego pose 计算 history 和 future。
3. 读取 `driving_command` 作为 4-way command。
4. 读取前视相机 `CAM_F0`。
5. 用本地 DINOv2 提取 CLS feature。
6. 保存 `train.pt` / `val.pt`。

输出还包含：

- `command_vocab`
- `dx_range`
- `dy_range`
- `vis_dim`
- `horizon`

这些元信息会被 `train_navsim_vision.py` 用于设置 AutoVLA action tokenizer。

## 5. 通用 VLA 模型

通用 VLA 路径由三个部分组成：

```text
ContextEncoder -> LatentReasoningBackbone -> ActionHead
```

入口文件：`src/driving_e2e_vla/models/vla.py`

### 5.1 ContextEncoder：早融合 token 化

文件：`src/driving_e2e_vla/models/encoders.py`

输入 batch 包含：

```text
ego_state
history
route_intent
nav_command
agents
agents_mask
```

编码方式：

- ego state 经 `ego_proj` 投影为一个 token。
- history 先做时间平均，再经 `hist_proj` 投影为一个 token。
- route intent 经 `route_proj` 投影为一个 token。
- nav command 经 embedding 得到一个 token。
- 每个 agent 经 `agent_proj` 投影为 agent tokens。
- 每类 token 加 learned type embedding。
- 使用 `agents_mask` 构造 transformer key padding mask。

输出：

```text
tokens: [B, 4 + num_agents, d_model]
mask:   [B, 4 + num_agents]
```

这就是合成 VLA 路径中的 early fusion。

### 5.2 LatentReasoningBackbone：隐空间 reasoning

文件：`src/driving_e2e_vla/models/backbone.py`

该模块使用一组可学习 latent tokens 作为 reasoning queries：

```text
latent tokens + context tokens -> TransformerEncoder -> latent summary
```

流程：

1. 初始化 `num_latent_tokens` 个 learnable latent。
2. 把 latent 拼到 context tokens 前面。
3. 输入 Transformer Encoder。
4. 可通过 `reasoning_steps` 重复运行 encoder，模拟 recurrent-depth reasoning。
5. 取 latent 输出的均值，经过 LayerNorm，得到条件向量 `cond`。

输出：

```text
cond: [B, d_model]
```

算法含义：

- reasoning 发生在连续隐空间。
- 不生成显式文字推理链。
- action head 从 latent summary 中并行读出轨迹。

### 5.3 DrivingVLA

文件：`src/driving_e2e_vla/models/vla.py`

`DrivingVLA` 负责组装：

```python
self.encoder = ContextEncoder(cfg)
self.backbone = LatentReasoningBackbone(cfg)
self.head = build_head(cfg)
```

核心 API：

```text
cond(batch)        -> [B, d_model]
compute_loss(batch)
predict(batch)    -> [B, horizon, traj_dim]
```

## 6. 三类动作头

三类动作头共用同一个 encoder/backbone，只替换轨迹输出方式。

### 6.1 RegressionHead

文件：`src/driving_e2e_vla/models/heads/regression.py`

最简单的 baseline：

```text
cond -> MLP -> future trajectory
```

训练目标：

```text
MSE(pred_traj, target_traj)
```

优点：

- 简单、稳定、训练快。

缺点：

- 多模态未来容易被平均。
- 分叉决策中可能输出“中间路线”。

### 6.2 FlowHead

文件：`src/driving_e2e_vla/models/heads/flow.py`

实现 rectified-flow 风格轨迹生成。

训练时：

1. 采样高斯噪声轨迹 `x0`。
2. 真实轨迹为 `x1`。
3. 随机采样时间 `t`。
4. 构造中间状态：

```text
x_t = (1 - t) * x0 + t * x1
```

5. 速度场目标：

```text
v_target = x1 - x0
```

6. 模型学习：

```text
v_pred = f(x_t, t, cond)
loss = MSE(v_pred, v_target)
```

推理时：

```text
x = 0
for t in steps:
  x = x + dt * f(x, t, cond)
```

优点：

- 比纯回归更适合多模态轨迹。

缺点：

- 采样需要多步积分。
- 当前实现是轻量原型，不是完整 diffusion/flow 系统。

### 6.3 ActionTokenHead

文件：`src/driving_e2e_vla/models/heads/action_token.py`

把连续轨迹增量离散为 token。

步骤：

1. 把未来轨迹转成 per-step delta：

```text
delta_t = traj_t - traj_{t-1}
```

2. 对每个维度做区间归一化。
3. 按 `action_vocab` 分桶。
4. 得到：

```text
tokens: [B, H, D]
```

训练目标：

```text
CrossEntropy(logits, tokenized_target)
```

推理：

1. 每个 horizon step、每个维度预测一个离散 bin。
2. 取 argmax。
3. detokenize 成 delta。
4. 对 delta 做 cumulative sum 得到轨迹。

优点：

- 离散 token 更接近大模型 action modeling。
- 有利于表达多模态决策。
- 并行解码，推理延迟低。

缺点：

- 受 bin resolution 限制。
- token range 设置不合理会造成 clipping。

## 7. AutoVLA 自回归模型

文件：`src/driving_e2e_vla/models/autovla.py`

该模型使用单一自回归解码器生成 action-token 轨迹。

### 7.1 ActionTokenizer

`ActionTokenizer` 面向真实数据路径，只处理 2D 未来轨迹 `(x, y)`。

tokenize：

```text
future trajectory -> per-step (dx, dy) -> 2D grid token
```

如果：

```text
vx = 24
vy = 20
```

则词表大小：

```text
vocab = vx * vy = 480
```

一个 token 同时表示当前 step 的 `dx` 和 `dy` 所在网格。

detokenize：

```text
token -> grid center (dx, dy) -> cumulative sum -> future trajectory
```

### 7.2 Context memory tokens

AutoVLA 的 context 由若干 memory tokens 组成：

```text
ego token
history token
instruction token
command token
optional vision token
```

具体编码：

- `ego_state` -> Linear -> ego token。
- `history` flatten -> Linear -> history token。
- `instruction_ids` -> word embedding -> mean pooling -> instruction token。
- `command_id` -> command embedding -> command token。
- `vis_feat` -> LayerNorm + Dropout + bottleneck MLP -> vision token。

输出：

```text
memory: [B, 4 or 5, d_model]
```

### 7.3 自回归 action decoder

AutoVLA 使用 Transformer Decoder。

训练时 teacher forcing：

```text
input:  [BOS, a1, a2, ..., a_{H-1}]
target: [a1,  a2, ..., a_H]
```

decoder 使用 causal mask，保证第 `t` 步只能看到之前的 action token。

损失：

```text
CrossEntropy(logits.reshape(-1, vocab), tokens.reshape(-1))
```

推理时：

```text
tokens = []
input = [BOS]
for t in horizon:
  logits = decoder(input, memory)
  token = argmax(logits[-1])
  tokens.append(token)
  input.append(embedding(token))
trajectory = detokenize(tokens)
```

算法意义：

- 轨迹被看成 action language。
- 模型学习的是 next-action-token prediction。
- 这和大语言模型 next-token modeling 的训练范式一致。

## 8. 训练流程

### 8.1 通用 SFT

文件：`src/driving_e2e_vla/training/sft.py`

适用于 `DrivingVLA` 三类 head。

流程：

1. 设置随机种子。
2. 选择设备：MPS > CUDA > CPU。
3. 构建 DataLoader。
4. 初始化 `DrivingVLA(cfg)`。
5. 使用 AdamW 优化。
6. 每个 batch：
   - 移动到 device。
   - `loss = model.compute_loss(batch)`。
   - 反向传播。
   - gradient clipping。
   - optimizer step。

输出：

```text
model, history
```

其中 `history` 是每个 epoch 的平均训练 loss。

### 8.2 AutoVLA SFT

文件：`src/driving_e2e_vla/training/autovla_sft.py`

适用于真实 nuPlan/NAVSIM cache。

核心差异：

- 使用 `AutoVLAConfig`。
- 使用 `AutoVLA`。
- 默认 collate 是 `collate_nuplan`。
- NAVSIM 视觉训练时传入 `collate_navsim`。
- 词表大小来自 dataset vocab。

训练目标是 next-token CE loss。

### 8.3 闭环 RL / RFT-style alignment

文件：`src/driving_e2e_vla/training/rl.py`

该模块实现一个轻量 REINFORCE 对齐流程，只支持 `action_token` head，因为它天然给出离散分布和 log prob。

核心对象：

- `model`：待优化策略。
- `anchor`：冻结的 SFT 模型副本。
- `ReactiveDrivingEnv`：闭环环境。
- `Categorical(logits)`：action-token 分布。

每轮训练：

1. 从 dataset 采样 batch。
2. env reset。
3. 每个闭环 step：
   - 编码当前 obs。
   - 得到 action-token logits。
   - 从 categorical 分布采样 token。
   - 记录 log prob 和 entropy。
   - 用 anchor 计算 KL。
   - detokenize 得到轨迹。
   - env 执行第一步，返回 reward。
4. 累积 episode return。
5. 计算 advantage：

```text
adv = normalize(ep_return)
```

6. 优化目标：

```text
loss =
  - advantage * log_prob
  - entropy_coef * entropy
  + kl_coef * KL(policy || anchor)
```

算法意义：

- SFT 保证模型靠近 expert 行为。
- RL reward 直接优化闭环目标，如安全、舒适、progress、command-following。
- KL anchor 防止策略远离 SFT 分布，降低 reward hacking。

这就是项目里的 RFT/RL alignment 原型。

## 9. 评估体系

### 9.1 ADE / FDE

文件：`src/driving_e2e_vla/evaluation/metrics.py`

ADE：

```text
mean_t || pred_t - gt_t ||
```

FDE：

```text
|| pred_H - gt_H ||
```

代码只比较 `(x, y)`，不会把 heading 纳入 ADE/FDE。

### 9.2 Command-following

同文件：`metrics.py`

逻辑：

1. 取预测轨迹最后一步的横向位置 `y_final`。
2. 查当前 command 期望横向方向。
3. 如果期望直行，则 `abs(y_final) < threshold`。
4. 如果期望左/右，则检查方向和最小横向位移。

这个指标替代了超视距 route-level 规划指标，用于本项目局部导航范围。

### 9.3 AutoVLA 开环评估

文件：`src/driving_e2e_vla/evaluation/autovla_eval.py`

流程：

1. 遍历 dataset。
2. 调用 `model.predict(batch)` 自回归生成轨迹。
3. 拼接所有预测和 GT。
4. 计算 ADE/FDE。

输出：

```text
{
  "ade": ...,
  "fde": ...,
  "n": ...
}
```

### 9.4 Reactive rollout

文件：`src/driving_e2e_vla/evaluation/closed_loop.py`

包含两个评估：

#### `rollout_eval`

一次性预测整条轨迹，然后用 constant-velocity agents 做碰撞 proxy。

输出：

```text
reactive_collision_rate
mean_progress_m
n
```

#### `closed_loop_eval`

多步闭环：

```text
obs -> model.predict -> env.step first waypoint -> obs -> ...
```

输出：

```text
cl_mean_return
cl_collision_rate
cl_command_following
n
```

## 10. 安全模块

### 10.1 SafetyGuardian

文件：`src/driving_e2e_vla/safety/guardian.py`

它对模型输出做确定性检查：

1. collision：
   - 将 agent 按 constant velocity rollout。
   - 计算 ego trajectory 与所有 agent 的最小距离。
   - 小于 `collision_radius` 则违规。
2. off-road：
   - 检查横向绝对值是否超过 `max_abs_lateral`。
3. overspeed：
   - 检查连续 waypoint 的位移是否超过 `max_step_speed`。
4. 如果违规：
   - 用 `_brake_fallback()` 替换原始轨迹。

### 10.2 DrivingPolicy

文件：`src/driving_e2e_vla/policy.py`

`DrivingPolicy` 把模型和 guardian 包起来：

```text
batch -> model.predict -> guardian.check_batch -> safe trajectory + reports
```

它体现项目原则：

```text
VLA 不掌握最终安全裁决权。
```

## 11. 脚本入口

### 11.1 `scripts/demo.py`

合成环境端到端 demo：

```text
train three heads -> evaluate -> rollout -> safety fallback rate
```

适合快速展示：

- regression / flow / action-token 对比。
- ADE/FDE。
- command-following。
- collision proxy。
- safety fallback rate。

### 11.2 `scripts/train_sft.py`

训练单个通用 VLA head，并保存 checkpoint。

常用参数：

```bash
python scripts/train_sft.py --head action_token --epochs 8 --out outputs/action_token.pt
```

### 11.3 `scripts/train_rl.py`

先训练 action-token SFT，再做闭环 RL 对齐。

输出：

```text
SFT   : return / collision / cmd-follow
SFT+RL: return / collision / cmd-follow
```

### 11.4 `scripts/train_autovla_nuplan.py`

在真实 nuPlan cache 上训练 AutoVLA。

输出：

```text
train size
val size
instruction vocab size
action vocab size
REAL nuPlan val ADE/FDE
```

### 11.5 `scripts/build_navsim_cache.py`

从 NAVSIM/OpenScene logs 构建视觉 cache。

输出：

```text
data/navsim/train.pt
data/navsim/val.pt
```

### 11.6 `scripts/train_navsim_vision.py`

做视觉消融：

```text
state + command
state + command + DINOv2 vision token
```

输出：

```text
CE loss
ADE
FDE
vision token relative change
```

## 12. 测试覆盖

测试位于 `tests/`。

| 测试文件 | 覆盖内容 |
| --- | --- |
| `test_data.py` | 合成数据 shape、determinism、command 方向 |
| `test_models.py` | 三类 head 的 loss/predict、recurrent depth、padding mask |
| `test_heads.py` | action-token tokenize/detokenize |
| `test_autovla.py` | AutoVLA tokenizer、自回归预测、单 batch overfit |
| `test_navsim_vision.py` | vision token 是否接入 memory |
| `test_training_eval.py` | SFT loss 是否下降、ADE/FDE、command-following |
| `test_rl.py` | reactive env、RL 是否运行、head 类型限制 |
| `test_safety_policy.py` | guardian 与 policy 基础行为 |

## 13. 算法链路总结

### 13.1 通用 VLA 链路

```text
DrivingSample
  -> ContextEncoder
  -> LatentReasoningBackbone
  -> Regression / Flow / ActionToken head
  -> future_traj
```

训练：

```text
SFT imitation learning
```

评估：

```text
ADE/FDE + command-following + rollout collision proxy
```

### 13.2 AutoVLA 链路

```text
ego_state + history + instruction + command + optional vision
  -> memory tokens
  -> TransformerDecoder
  -> autoregressive action tokens
  -> detokenized future trajectory
```

训练：

```text
next-token cross entropy
```

评估：

```text
open-loop ADE/FDE
```

### 13.3 RL/RFT 对齐链路

```text
SFT action-token policy
  -> sample action-token trajectories
  -> reactive env reward
  -> REINFORCE objective
  -> KL(policy || frozen SFT anchor)
  -> aligned policy
```

优化目标：

```text
safety + comfort + progress + command-following
```

## 14. 当前实现边界与注意事项

这是研究原型，以下点需要在解释结果时主动说明：

1. 合成数据只用于验证链路和 action representation，不代表真实驾驶 benchmark。
2. NAVSIM mini 数据量很小，视觉 token 可能学习场景身份而不是泛化感知能力。
3. 当前 AutoVLA eval 主要报告整体 ADE/FDE，建议后续增加 per-command 指标，避免样本分布不均掩盖少数 maneuver。
4. safety guardian 是 deterministic post-check，但当前 fallback 仍建议增加二次校验。
5. reactive env 是轻量 proxy，不是真 nuPlan/NAVSIM closed-loop simulator。
6. closed-loop RL 是 REINFORCE-style 原型，可称为 RFT-style alignment，但不应夸大为完整工业级 RLHF/RFT 系统。
7. 真实数据和模型权重不随仓库发布，运行相应脚本时必须通过 CLI 指定缓存、数据集和模型路径。

## 15. 后续增强建议

### 15.1 工程增强

- 为 `SafetyGuardian` 增加首步速度检查和 fallback 二次校验。
- 为 `DrivingPolicy` 自动处理 model/batch device。
- 增加 checkpoint load/save 的统一工具。

### 15.2 评估增强

- 增加 per-command ADE/FDE。
- 增加轨迹可视化，包括 GT、prediction、agents、fallback。
- 增加 token clipping ratio，检查 action-token range 是否合理。
- 增加 closed-loop failure case mining。
- 增加 safety/comfort/progress reward 分项统计。

### 15.3 算法增强

- 视觉 token 从单帧前视扩展到多摄、多帧。
- 对视觉分支加辅助监督，如前车距离、占据、可行驶区域。
- 引入 route polyline token，而不只是 high-level command。
- 对 AutoVLA action-token 做 beam search 或 best-of-N。
- 用 DPO/IPO 等 preference optimization 替代或补充 REINFORCE。
- 接入真实 NAVSIM/nuPlan closed-loop simulator。

这份代码的核心不是追求最大模型规模，而是把端到端驾驶 VLA 的关键研发闭环跑通：数据、模型、动作表示、模仿学习、强化对齐、评估和安全边界。
