# OpenDDE v2 单卡推理加速

[English README](../README.md) · [基准测试与逐例回退](BENCHMARKS.md) · [上游原始说明](../README.upstream.md)

本分支从 [sokrypton/colabfold-cuda 的 b3b5187](https://github.com/sokrypton/colabfold-cuda/commit/b3b5187eb624132aa8ab1593cad1dd4793c9d7d9) 派生，提供定稿 v8 的 H100 和 A100 内核、精度策略、自适应停步和显存调度。优化代码位于 `opendde-v2/`，原来的 `./build.sh` 和 `./cf-af3` 保留上游行为。这里提供原生源码构建，模型权重、CCD、评测输入和 SIF 均未随仓库上传。

**RTX 3090 可用 [v9 镜像](sif/)。** v9 只在单张可见 A100 或 H100 上为 OpenDDE v2 选择 v8，其余设备或模型按原始 cf-af3 的能力运行。已在 RTX 3090 24 GB 上实测 OpenDDE v2、Mol-1 和 Protenix v2，三者的输出均与原版逐字节一致。镜像可用 `--original --model=opendde_v2` 强制原版，用 `--show-target` 查看 `route`。原生优化构建和[原 v8 镜像](BENCHMARKS.md#hardware-checks)仍限 A100 和 H100。封装 v9 需提供两个原始镜像。

## 速度和精度

以下整体提速包含减少主干轮数和扩散步数的收益。原版运行 20 轮和 200 步，优化默认配置运行 8–20 轮和 144 步。

以下为 CUDA 12.6.77 历史测试，基线均为同型号、同显存容量的原始 cf-cuda。每例固定 101–105 五个种子，每个种子五个候选，按原生排名选出第一名计算 DockQ。

| GPU | 样本数 | 原版 → 优化版总耗时 | 整体加速 | 平均首选 DockQ | 降幅超过 0.05 |
|---|---:|---:|---:|---:|---:|
| H100 80 GB | 100 | 12,525.73 → 4,867.31 秒 | **2.573×** | 0.48801 → 0.48030 | 6 例 |
| A100 80 GB | 84 | 17,288.62 → 7,490.35 秒 | **2.308×** | 0.49171 → 0.49281 | 5 例 |

自动停步占 H100 和 A100 总节时的 71.56% 和 85.40%。按每例实际执行轮次折算，单轮主干分别加速 1.306× 和 1.109×。两组测试的输入范围和执行条件有差异，详见[统计口径](BENCHMARKS.md#protocol)。

**个别输入可能明显退化。** H100 上 12UB 的首选 DockQ 从 0.52618 降至 0.01286，9WC7 下降 0.70712。A100 上 9XTH 下降 0.55453。A100 40 GB 只有早期 6 例补充测试。新编译器、新设备及不同输入需要单独验证。

## 构建

在 Linux x86-64 上使用 Git、GNU patch、Python 3.9 以上、兼容 CUDA 的 C++17 编译器和完整 CUDA Toolkit。运行需要相应的 NVIDIA 驱动、cuBLAS 和 libzstd。两套引擎已在 WSL 的 Ubuntu 22.04 上使用 CUDA 13.2 和 GCC 11 编译、链接，并经 `cuobjdump` 核对设备代码。这次新编译的二进制尚未在 A100 和 H100 上复跑推理。

```bash
git clone --branch opendde-v2-optimized --recurse-submodules https://github.com/fc-jian/colabfold-cuda.git
cd colabfold-cuda
export CUDA_HOME=/usr/local/cuda
python3 opendde-v2/build.py --arch both --verify
opendde-v2/build/opendde-v2 --info
```

只构建 A100 用 `--arch sm80`，只构建 H100 用 `--arch sm90a`。脚本在临时目录应用补丁。使用 `--verify` 可以核对两个架构各自的 CUDA 源码、头文件和精度配置。无 GPU 环境可执行以下检查。

```bash
python3 opendde-v2/build.py --prepare-only
python3 -m unittest discover -s opendde-v2/tests -v
```

## 准备权重和输入

请先阅读 [OpenDDE v2 模型条款](https://huggingface.co/sokrypton/af3-any-model/blob/main/opendde/LICENSE-OpenDDE-v2.md)。已有权重缓存和 `components.cif` 时，直接设置 `WEIGHTS`、`CCD`。初次下载可使用上游工具，需要联网、curl 和 gzip。

```bash
export WEIGHTS="$HOME/.cache/localfold"
bash build.sh featurise
cpp/featurise/fetch-weights --weights-dir="$WEIGHTS" opendde_v2 ccd
export CCD="$WEIGHTS/ccd/components.cif"
```

使用内嵌 MSA 和模板的 AF3 JSON。仅暴露一张 GPU。调度系统内保留作业分配的 `CUDA_VISIBLE_DEVICES`。通过统一入口运行，让启动器在内核初始化前选定配置。

```bash
BIN=opendde-v2/build/opendde-v2
"$BIN" --show-target
"$BIN" --job=job.json --out=fold.cif --weights-dir="$WEIGHTS" --ccd="$CCD"
```

- 同时省略 `--recycles` 和 `--steps`，每个种子自动执行 8–20 轮主干。全局和跨链距离的 RMS 变化连续两次均低于 0.35 Å 时停步。扩散保留原 200 步网格的前 121 次随机更新，将尾段缩至 23 步。
- 仅指定 `--recycles=N` 时固定 N+1 轮，保留 144 步扩散。仅指定 `--steps=M` 时固定 10 轮主干和 M 步扩散。
- `--recycles=19 --steps=200` 可匹配原版计算轮数，仍使用优化内核和混合精度。复测原版基线请使用上游 `./cf-af3` 指定 `--model=opendde_v2`，对齐种子、采样数、MSA 上限和输入。
- H100 在 36 个块上使用 FP8，配合 TMA、WGMMA、长序列 Triangle Attention 和残差融合。A100 在 47 个块上使用 INT8，按形状选择 48 或 64 键宽。两种策略均包含出向投影。

## 5 × 5 推理与显存策略

下面以展开前 600 个 token 为例。请填写输入实际 token 数，并指定尚未存在的工作目录。

```bash
python3 opendde-v2/run5x5.py job.json results-600 \
  --tokens 600 --weights "$WEIGHTS" --ccd "$CCD"
```

程序会根据长度、结构展开长度和显存选择工作区及采样批量。长输入或显存紧张时按种子启动独立进程，释放上一个种子的图缓存。运行结束会校验 25 个候选、预算和精度掩码，并把首选结构路径、计时和调度信息写入 `results-600/result.json`。加 `--prepare-only` 可以离线预览输入和命令，实际分批取决于运行时的显存。

脚本接受 2–1,024 个 token，历史完整复合物 5 × 5 测试最长为 911 个 token。显存策略可降低 OOM 风险。长序列优先使用 80 GB 卡，并核对[分批阈值和验证范围](BENCHMARKS.md#memory-policy)。
