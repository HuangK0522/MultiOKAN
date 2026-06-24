代码提交流程：
在Ubuntu服务器（huangk账号下进行修改）-->把修改好的程序上传到超算scxk670@ln1对应的目录下-->在超算上提交sbatch脚本进行训练，禁止直接在登陆节点上运行程序
# MultiOKAN-case-ball — 项目说明与上下文

> 本文档供新开会话的 AI 快速上手项目，记录代码结构、研究背景、历史改动、当前状态、运行规范、精度评估与待改进方向。
> 更新日期：2026-06-23

---

## 1. 项目简介

本项目是一个**两阶段算子学习 (Operator Learning) 框架**，用于预测可压缩流动 (ShockHeBubble 工况) 中密度场 ρ 随时间的演化。

**核心思想**：先用 AE (Autoencoder) 学到流场的低维潜表示，再用 DON (DeepONet) 在潜空间预测时间演化，最后通过 AE Decoder 还原物理场。

```
原始场 x(t=0)  ──┬─→ AE Encoder ─→ 潜变量 z(t=0) ─→ DON(z₀, t) ─→ ẑ(t) ─→ AE Decoder ─→ x̂(t)
                 └──── train ────┘                  └──── train ────┘
```

---

## 2. 研究背景

- **工况**：ShockHe Bubble interaction (激波-氦气泡相互作用)。冲击波穿过低密度气泡导致界面剧烈变形，产生**强间断面**和**涡量结构**。
- **数据集**：`../ShockHeBubble/dataset.npy`，1000 个样本，128×128 网格，时间 t=0.0~3.0 (15 个时间快照，dt=0.2 但 0.4 跳过)。
- **目标变量**：ρ (密度，channel 0)，物理范围约 [0.137, 9.05]。
- **挑战**：传统神经网络对**激波间断**预测困难，容易过度光滑 (over-smoothing)。本项目尝试用 KAN (Kolmogorov-Arnold Network) 和卷积 AE 组合改善。

---

## 3. 整体架构

### 3.1 顶层入口

`main.py` 串起完整 4 阶段管线：

```python
def AE_DON(modelnameAE='ShockHeBubble-ae-kan', modelnameDON='ShockHeBubble-don-kan'):
    presetting(modelnameAE)        # 阶段 1: 计算并保存数据统计量
    AE(modelnameAE)                # 阶段 2: 训练 AE (编码-解码)
    inference_AE(modelnameAE)      # 阶段 3: AE 推理，导出潜表示
    predata(modelnameAE, modelnameDON)  # 阶段 4a: 准备 DON 训练数据
    DON(modelnameAE, modelnameDON) # 阶段 4b: 训练 DON
```

SLURM 提交脚本：`run.sh` (sbatch -J huangkai-full -p gpu_5090 --gpus=1)

### 3.2 目录结构

```
MultiOKAN-case-ball(1)/
├── main.py                       # 顶层管线入口
├── main_AE.py / main_DON.py      # AE / DON 训练循环
├── inference_AE.py               # AE 推理 + 潜变量导出
├── predata.py                    # presetting + predata (统计量 + DON 训练数据准备)
├── modeltrain.py                 # 训练/验证/测试 Trainer 主类
├── modelbuild.py                 # 根据 method 字符串构建方法实例
├── DataDefine.py                 # Dataset / DataLoader 定义
├── run.sh                        # SLURM 作业提交脚本
├── methods/                      # 方法层 (method = AE 训练逻辑 / DON 训练逻辑)
│   ├── template.py               # Trainer 基类
│   ├── base_method.py            # 抽象基方法
│   ├── l_deeponet.py             # l-deeponet (AE 阶段)
│   └── l_deepokan.py             # l-deepokan (DON 阶段，KAN 版 DON)
├── models/                       # 模型层 (模型组合：AE + DON 套件)
│   ├── l_deeponet_model.py       # AE_multi / AE_conv_multi / DON_multi / DON_conv_multi
│   └── l_deepokan_model.py       # KAN 版本对应模型
├── modules/                      # 底层网络模块
│   ├── ae_linear.py              # AE_multi 用的线性版编解码 (原作者)
│   ├── ae_kan.py                 # KAE: 基于 KAN-linear 层的编解码 (原作者)
│   ├── ae_conv.py                # KCAE: 卷积编解码 (当前在用)
│   ├── ae_convkan.py             # 卷积 + KAN 混合 (实验)
│   ├── don_linear.py / don_kan.py / don_conv.py / don_convkan.py
│   └── layers/                   # 各类 KAN 层 (gram, base 等)
├── core/
│   ├── metrics.py                # MSE/RMSE/MAE/MRE/SSIM 计算 (含 _rho 通道后缀)
│   ├── lossfun.py                # MSE / MSE_SSIM 等组合损失
│   ├── act_funs.py / optim_*.py / recorder.py
├── Model/                        # 训练产物 (按 modelname 分目录)
│   ├── ShockHeBubble-ae-kan/     # AE 训练 checkpoints / logs / pic / saved
│   └── ShockHeBubble-don-kan/    # DON 训练 checkpoints / logs / pic / saved
└── runfiles/GPU/{dsub,slurm}/    # 不同平台的运行脚本模板
```

### 3.3 method-model 注册

`modelbuild.py` 按 `setup_config.method` 字符串选择 method 类：

| method 字符串    | 方法类      | 阶段        | 当前使用的 model_type                              |
|------------------|-------------|-------------|----------------------------------------------------|
| `l-deeponet`     | L_DeepONet  | AE 训练     | `AE_conv_multi` (KCAE，当前) 或 `AE_multi` (KAE，原作者) |
| `l-deepokan`     | L_DeepOKan  | DON 训练    | `DON_multi` (KAN-branch + KAN-trunk DON)           |

---

## 4. 当前网络配置 (2026-06-23 之后)

### 4.1 KCAE (卷积自编码器，无跳跃连接)

`Model/ShockHeBubble-ae-kan/checkpoints/settings.json` 关键字段：

```json
{
  "setup_config": {
    "method": "l-deeponet",
    "lossfun": "MSE_SSIM",
    "max_epoch": 1500,
    "per_device_train_batch_size": 128
  },
  "model_config": {
    "model_type": "AE_conv_multi",
    "AE_channels": [128, 128, 128],
    "latent_dim": 512,
    "actfun": "silu",
    "mid_conv": true,
    "tanh": false,
    "norm": "Batch",
    "kernel_size": 3,
    "stride": 2
  },
  "optim_config": { "optim": "adamw", "lr": 4e-4 },
  "sched_config": { "sched": "onecycle", "final_div_factor": 1e4 }
}
```

### 4.2 DOK (KAN 版 DeepONet)

`Model/ShockHeBubble-don-kan/checkpoints/settings.json` 关键字段：

```json
{
  "setup_config": {
    "method": "l-deepokan",
    "lossfun": "MSE",
    "max_epoch": 1000
  },
  "model_config": {
    "kan_type": "base",
    "model_type": "DON_multi",
    "latent_dim": 512,
    "branch_layers": [512, 512, 512, 512, 512, 512],
    "branch_actfun": "silu",
    "branch_type": "gram",
    "trunk_layers":  [128, 128, 128, 128, 128, 128],
    "trunk_actfun": "silu",
    "trunk_type": "gram",
    "tf": true,
    "mf": false,
    "p": 32,
    "kan_config": { "degrees": 3 }
  },
  "optim_config": { "optim": "adamw", "lr": 2e-4 },
  "sched_config": { "sched": "step", "decay_rate": 0.5, "decay_epoch": 200 }
}
```

> ⚠ **关键约定**：DON 的 `latent_dim` 必须与 AE 一致 (512)；
> DON 的 `data_mean/std/max/min` 第二维由 `predata()` 阶段自动覆盖（基于实际潜变量统计），settings.json 里写的占位值不会真正生效。

---

## 5. 历史问题与已做改动

### 5.1 U-Net Skip 跳跃连接 → 已移除 ⚠

**问题**：早期版本（6/15-6/22）KCAE 在 conv encoder/decoder 之间加了 U-Net 风格的跳跃连接 (skip connections)，导致 DON 预测**严重塌陷** (predictions 趋于均值场)。

**根因分析**：skip 让 AE encoder/decoder 之间可以直接旁路传递空间信息，使得**潜变量 z 不必承载完整重建信息**。DON 在潜空间训练时学到的是不完整的低维流形，最终重建出错。

**修复**：完全移除 `ae_conv.py` 中的 skip 分支，恢复纯瓶颈结构。当前代码已干净，无 skip 残留。

### 5.2 Job 847624 失败（6/23 中午）

**症状**：sbatch 提交后 `main_847624.out` 0 字节，stderr 报 `FileNotFoundError: './Model/ShockHeBubble-ae-kan/checkpoints/settings.json'`。

**根因**：之前的清理操作删除了 AE 与 DON 的 `checkpoints/` 子目录，包括 `settings.json`。但 `presetting()` 依赖该文件读取上次配置。

**修复**：
- 从训练日志头部还原 AE/DON 两份 `settings.json`，scp 上传到远端 `checkpoints/` 下。
- 备份在本地：`/tmp/restore_ae_settings.json`、`/tmp/restore_don_settings.json`。

### 5.3 数据集范围变化

历史训练日志中 `data_max` / `data_mean` 有过两套：

| 时期 | data_max (ρ) | data_mean (ρ) | 推测原因 |
|------|--------------|---------------|---------|
| 6/4 之前 (KAN-linear 原作者) | 5.21 | 2.26 | 用了较小的子集或较早版本的 dataset.npy |
| 6/12 之后 (KCAE) | 9.05 | 3.16 | 全量数据集，含强激波区 |

→ 直接对比两个时期的物理空间 MSE 时需要注意 range 差异，使用 **相对 RMSE = RMSE / range** 才公平。

---

## 6. 远端运行规范 ⚠⚠⚠

**HPC**：派拉云 Paratera (登录主机 `ssh paratera`)。

### 严禁行为

1. **登录节点禁止运行/测试程序** — 管理员会杀进程甚至封号。仅允许编辑、配置查看、`sbatch` 提交。
2. **不要在 AI 会话里直接帮用户运行训练** — 用户的工作流是 AI 改代码，用户自己提交 sbatch。AI 仅做诊断、修改、配置准备。

### 允许的操作

- ssh 登录后只做：`cat`/`tail`/`grep` 查日志、`vim` 改代码、`sbatch run.sh` 提交、`scancel/squeue/parajobs` 管理作业。
- 编辑进程数限制：≤ 2 个，避免登录节点负载过高。

### 作业提交

```bash
sbatch --gpus=1 -p gpu_5090 ./run.sh    # 5090 卡, 8 核 / 126 GB
sbatch --gpus=1 -p gpu_4090 ./run.sh    # 4090 卡, 6 核 / 60 GB
```

- 单卡作业默认管线：`python3 main.py` → 4 阶段全跑。
- 输出文件：`main_<jobid>.out` (stdout)、`main_<jobid>.err` (stderr)、各阶段日志在 `Model/<modelname>/`。

### 远端工作目录

```
/data/run01/scxk670/huangkai/MultiOKAN-case-ball(1)/
```

---

## 7. 精度评估 (2026-06-23 最新结果)

### 7.1 ρ 物理空间精度对比

**基线**：原作者 KAE+DOK (KAN-linear，`model_type: AE_multi`，`AE_layers: [1008, 256]`，`latent_dim: 256`)，对应 6/4 训练日志 `Model/ShockHeBubble-don-kan/train_20260604_205259.log` 的"Original"模式 (后 14 块 `ssim_rho`/`mse_rho`)。

**当前**：KCAE+DOK (`AE_conv_multi`，`latent_dim: 512`)，对应 6/23 训练日志 `Model/ShockHeBubble-don-kan/train_20260623_182135.log`。

| 帧 | KAE+DOK SSIM | KCAE+DOK SSIM | KAE+DOK MSE | KCAE+DOK MSE |
|---|---|---|---|---|
| after1  | 0.920 | **0.994** | 1.28e-3 | 4.50e-3 |
| after2  | 0.834 | **0.948** | 1.50e-2 | 2.25e-2 |
| after3  | 0.807 | **0.936** | 1.62e-2 | **1.72e-2** |
| after4  | 0.788 | **0.940** | 1.56e-2 | **9.78e-3** |
| after5  | 0.761 | **0.940** | 1.49e-2 | **6.77e-3** |
| after6  | 0.733 | **0.934** | 1.39e-2 | **4.72e-3** |
| after7  | 0.673 | **0.928** | 1.38e-2 | **4.61e-3** |
| after8  | 0.630 | **0.896** | 1.68e-2 | **4.32e-3** |
| after9  | 0.604 | **0.847** | 1.66e-2 | **4.06e-3** |
| after10 | 0.597 | **0.762** | 1.39e-2 | **3.23e-3** |
| after11 | 0.617 | **0.689** | 9.99e-3 | **2.52e-3** |
| after12 | 0.588 | 0.634 | 8.32e-3 | **1.98e-3** |
| after13 | 0.655 | 0.570 | 5.28e-3 | **1.60e-3** |
| after14 | 0.551 | 0.535 | 4.42e-3 | **1.33e-3** |
| **平均** | **0.697** | **0.825** | **1.19e-2** | **6.37e-3** |

**结论**：
- SSIM 平均提升 ~18% (0.697 → 0.825)
- MSE 平均下降 ~47% (1.19e-2 → 6.37e-3)
- 相对 RMSE：KAN-linear 2.15% → KCAE 0.90%（注意数据 range 不同：5.07 vs 8.91）

### 7.2 注意事项：指标空间区分

`core/metrics.py` 会根据是否传入 `scaler` 自动决定指标空间：

- `mode="Computed"` → 归一化空间 ([0,1] / 标准化后)
- `mode="Original"` → 反归一化后真实物理空间

KAN-linear 老日志会同时记录两套（共 30 个 `ssim_rho` 块 = 16 + 14），新 KCAE 日志只记一套（16 块）。**做对比时必须确认两边都是 "Original" 物理空间**，否则量纲不匹配。

`_rho` 后缀只是通道名 (来自 `data_use`)，**不代表物理空间**。

---

## 8. 待解决问题与改进方向

### 8.1 后期帧 (after10-after14) 间断面预测精度衰减

**现象**：t > 2.0 之后 SSIM 从 0.85 跌到 0.54，间断面位置 (尤其是激波前沿) 出现误差和模糊。

**5 类可尝试方向**（按改动量从小到大排序）：

1. **损失函数**
   - 现 DON 用 `lossfun: MSE`，改成 `MSE_SSIM` 同时优化结构相似度
   - 加 **Sobel 梯度损失** 或 **Total Variation** 正则，强化锐边
   - 加 **频域损失** (FFT)，强化高频成分

2. **AE 侧**
   - 在 conv encoder/decoder 底层加 **wavelet / edge-aware 分支**
   - 潜变量加 **sharpness 约束** (鼓励潜空间保留高频信息)
   - 试 `ae_convkan.py` (Conv + KAN 混合) 看是否对间断更友好

3. **DON / Trunk 结构**
   - Trunk 用 **SIREN** (周期激活) 或 **Fourier 特征编码**，提升对突变时间步的表征
   - 增加 `p` (latent split)，更多 branch-trunk 张量积分量
   - 加 **多尺度 trunk** (粗-细时间嵌入)

4. **训练策略**
   - **课程学习 (Curriculum Learning)**：先训 after1-7，收敛后再加 after8-14
   - **物理约束损失** (PINN-like)：Rankine-Hugoniot 关系作为软约束
   - **time-windowed warm-restart**：分时间段微调

5. **后处理**
   - 对预测场做 **shock detection** (基于密度梯度阈值)
   - 检测到的间断附近做 **local sharpening** (反卷积 / 频域增强)

### 8.2 数据集 range 不一致问题

历史 KAN-linear 训练用的 `data_max=5.21`，与当前 `data_max=9.05` 不一致。

**建议**：若要发表对比结果，用**当前 dataset.npy** 重新跑一次 KAN-linear baseline，配置改为：

```json
"model_type": "AE_multi",
"AE_layers": [1008, 256],
"latent_dim": 256,
"kan_type": "gram"
```

这样数据完全一致，对比最干净。代价：多跑一次约 6-8 小时卡时。

---

## 9. 关键日志与时间线

### AE 训练日志 (Model/ShockHeBubble-ae-kan/)

| 日志文件 | 模型 | 备注 |
|---------|------|------|
| `train_20260603_111401.log` ~ `train_20260611_203547.log` | KAE (`AE_multi`, latent_dim 256) | 原作者 KAN-linear 时代 |
| `train_20260612_182211.log` ~ `train_20260617_101604.log` | KCAE (`AE_conv_multi`, latent_dim 512) | 含 skip 跳跃连接 (已废) |
| `train_20260623_150348.log` | KCAE (`AE_conv_multi`, latent_dim 512) | **当前**，无 skip |

### DON 训练日志 (Model/ShockHeBubble-don-kan/)

| 日志文件 | 模型 | 备注 |
|---------|------|------|
| `train_20260603_*` ~ `train_20260611_222609.log` | DOK (`DON_multi`, latent_dim 256, gram) | 与 KAN-linear KAE 配对 |
| `train_20260622_164640.log` | DOK (`DON_multi`, latent_dim 512, gram) | 与含 skip 的 KCAE 配对 |
| `train_20260623_182135.log` | DOK (`DON_multi`, latent_dim 512, gram) | **当前**，与无 skip KCAE 配对 |

### SLURM 输出 (项目根目录 main_<jobid>.out)

| jobid | 日期 | 备注 |
|-------|------|------|
| 561164 | 6/11 | KAN-linear 完整管线 |
| 686059 | 6/17 | 含 skip KCAE 完整管线 |
| 828048 | 6/22 | 含 skip KCAE 完整管线 (最后一次) |
| 847624 | 6/23 | 失败 (settings.json 缺失) |
| 848684 | 6/23 | 无 skip KCAE 完整管线 (成功) |

---

## 10. 快速上手 Checklist (新 AI 会话用)

接手时按此顺序确认：

1. [ ] 读本文档全文
2. [ ] `ssh paratera` 进 `/data/run01/scxk670/huangkai/MultiOKAN-case-ball(1)/`
3. [ ] 看 `Model/ShockHeBubble-ae-kan/checkpoints/settings.json` 确认 AE 当前配置
4. [ ] 看 `Model/ShockHeBubble-don-kan/checkpoints/settings.json` 确认 DON 当前配置
5. [ ] `parajobs` / `squeue -u scxk670` 看是否有运行中作业
6. [ ] 任何代码修改后，本地 (用户 Mac) 与远端两侧都要同步 (用户负责传)
7. [ ] **绝不在登录节点跑 python，绝不替用户提交作业** — 由用户自己 sbatch

---

## 11. 联系与认证

- HPC 账户：`scxk670` (派拉云 zhongwei-1)
- 项目本地路径 (Mac)：`/Users/huangkai/Documents/总程序/MultiOKAN-case-ball(1)/`
- 项目远端路径：`/data/run01/scxk670/huangkai/MultiOKAN-case-ball(1)/`
- SSH 凭据：**敏感信息，不写入文档**。用户会手动提供给当前会话的 AI。

---

## 附录 A: 时间序列采样

`time_values` 共 15 个时间点 (t=0.0 到 3.0，不等距)：

```
[0.0, 0.2, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0]
```

- `data_after_num = 14`：DON 预测 after1..after14 共 14 帧（跳过 t=0.4，对应 time_values 索引 1..14）。
- `dt = 0.2`：标称时间步长，实际 time_values 不等距，因此代码以 `time_values` 为准。
- `t_norm = "Standard"`：trunk 输入的时间值做 Z-score 标准化后送入 DON。

## 附录 B: 数据预处理

- ρ (channel 0)：MinMax 归一化到 [0, 1]，逆变换需 `data_min`、`data_max`。
- 潜变量 z (channel 1，DON 用)：Standard 标准化 (Z-score)，`data_mean[1]`、`data_std[1]` 由 `predata()` 阶段动态计算。
- 设置文件里写的 z 通道统计量是占位值，会被覆盖。
