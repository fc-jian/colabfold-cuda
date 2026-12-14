# OpenDDE v2 单卡推理加速

[English README](../README.md) · [基准测试与逐例精度变化](BENCHMARKS.md) · [上游原始说明](../README.upstream.md)

本分支基于 [sokrypton/colabfold-cuda 的 b3b5187](https://github.com/sokrypton/colabfold-cuda/commit/b3b5187eb624132aa8ab1593cad1dd4793c9d7d9)。10.0 镜像在 Linux x86-64 上提供优化、通用和原版三个入口，覆盖 SM 8.x 和 9.0。`./build.sh` 和 `./cf-af3` 保留上游行为。仓库提供源码、构建方法和校验信息，镜像、模型、CCD 及输入需另行准备。

## 10.0 镜像的默认设置

[运行与构建](sif/README.md) · [实测版清单](sif/reference-v10/manifest.json) · [SHA-256](sif/reference-v10/FILES.sha256) · [22 组同卡对照](sif/reference-v10/paired.csv) · [68 次测量](sif/validation-v10.csv)

**从 9.0 迁移时请同时更换镜像和同目录的 `run5x5.py`。** 文件名仍为 `cf-cuda-od2-fast-x64-cu12.sif`，用 `--info` 确认 10.0。旧的 19 次额外回收对应 `--min-cycle 20 --max-cycle 20`。追加 `--steps 200` 可匹配原始基准的计算次数。需要原版引擎时显式指定模型和 `--original`。

| 模型 | 主干总轮数 | 扩散步数 | 默认引擎 |
|---|---:|---:|---|
| OpenDDE v2 | 8–20 自适应 | 144 非均匀 | 单张 H100、A100 用优化引擎，其余受支持设备用通用引擎 |
| Mol-1 | 固定 20 | 144 非均匀 | 通用引擎 |
| 其余受支持模型，含 Protenix v2 | 固定 10 | 200 | 通用引擎 |

`--min-cycle` 和 `--max-cycle` 均包含第一次主干计算，设成相同值就固定执行。仅给一端时沿用模型的另一端默认值，若越界则将未指定的一端移到给定值。新入口拒绝旧的额外回收次数参数。通用引擎沿用原模型的投影精度，按张量形状选择注意力、门控和归一化内核。[本版实测](sif/README.md#validation)区分等预算和默认预算。

### 核对本地镜像

将 `REL` 设为本地发布目录。在仓库根目录执行第一段命令可对照实测版的五个文件。自行构建的镜像可以有不同的哈希，使用该次构建生成的 `FILES.sha256` 和运行器。

```bash
CHECKS="$PWD/opendde-v2/sif/reference-v10/FILES.sha256"
(cd "$REL" && sha256sum -c "$CHECKS")
python3 -B "$REL/run5x5.py" --help
```

在单卡环境按[镜像使用方法](sif/README.md#using-an-existing-release)设置运行时，保留调度器分配的设备。`--show-target` 的 `route` 才是实际选路。A100 和两款 RTX 都能显示 `target=sm80`。OpenDDE v2 在 RTX 3090、4090 上默认选择 `portable`。运行完成后检查 `result.json` 中的 `engine`、`isolated` 和 `route.phases`。

## 3090 和 4090 实测

每种 GPU 上测试相同的四个 OpenDDE v2 用例，逐例在同一物理卡上比较原始 cf-cuda 的 20 轮、200 步和 10.0 通用引擎默认的自适应轮数、144 步。均为五个种子、每个种子五个候选，包含进程启动与输出。

| GPU | 原版 → 默认版（秒） | 加速比 | 平均首选 DockQ | 下降 > 0.05 |
|---|---:|---:|---:|---:|
| RTX 3090 24 GB | 1060.54 → 515.28 | 2.058× | 0.64064 → 0.43651 | 2/4 |
| RTX 4090 24 GB | 527.71 → 264.72 | 1.993× | 0.64825 → 0.44477 | 2/4 |

![两款 RTX 卡与原始 cf-cuda 的耗时及首选 DockQ 对照](sif/rtx-v10.png)

3090 上的 10ND 和 9XTH 均下降超过 0.35，9XTH 在两次原始镜像测试之间也有较大波动。四例结果不足以外推总体精度。详见[同预算、缩短扩散与早停的拆分](sif/validation-v10.md)。Mol-1 和 Protenix v2 在四种 GPU 上的等预算验证共 960 份文件全部匹配。

[收紧早停阈值的配对实验](benchmarks/early-stopping/)在两款 RTX 上比较了三个阈值和固定 20 轮。4090 观察组的阈值从 0.35 收紧到 0.20 Å 后，平均首选 DockQ 从 0.44477 升至 0.66329，复测的加速比从 1.991× 降至 1.221×。4090 另四例耗时增加，平均分几乎不变。3090 的 9XTH 在 0.20 Å 下比同卡固定 20 轮、144 步低 0.226 DockQ。标准镜像保留 0.35 Å。

## v8 的 100 例历史结果

**固定 20 轮主干、200 步扩散时，H100 加速 1.269×，A100 加速 1.093×。** 同时缩短扩散并启用自适应停步后，总提速为 2.573× 和 2.323×。两张卡均为 80 GB，各自对照同型号、同容量的原始 cf-cuda。

两张卡使用同一组 100 例，长度 236–911 token。每例种子 101–105，各生成 5 个候选。各配置独立按 CSV 中未舍入的 `ranking_score` 选首名，再用 DockQ 2.1.3 评分。下表按总时间求比值，每张卡的“较上行”依次衡量内核及精度、扩散步数和主干轮数的变化。

| GPU | 配置 | 实际轮数 / 步数 | 每例秒数 | 较上行 | 较原版 | 平均首选 DockQ |
|---|---|---:|---:|---:|---:|---:|
| H100 | 原始 cf-cuda | 20 / 200 | 125.26 | — | 1.000× | 0.48801 |
| H100 | v8 同预算 | 20 / 200 | 98.71 | 1.269× | **1.269×** | 0.49082 |
| H100 | 缩短扩散 | 20 / 144 | 96.46 | 1.023× | 1.299× | 0.49115 |
| H100 | 自适应停步 | 8–20 / 144 | 48.67 | 1.982× | **2.573×** | 0.48030 |
| A100 | 原始 cf-cuda | 20 / 200 | 233.97 | — | 1.000× | 0.48399 |
| A100 | v8 同预算 | 20 / 200 | 214.07 | 1.093× | **1.093×** | 0.48742 |
| A100 | 缩短扩散 | 20 / 144 | 209.39 | 1.022× | 1.117× | 0.48684 |
| A100 | 自适应停步 | 8–20 / 144 | 100.70 | 2.079× | **2.323×** | 0.48245 |

两组固定预算在同卡配对。原版与默认组沿用 H100 的 100 例和 A100 的 84 例历史数据，另补 A100 的 16 例。不同批次会影响计时。扩展到 100 例后包含曾用于筛选或与其相关的输入。[原 84 例留出结果和逐例差异](BENCHMARKS.md)单独保留。

**单例精度可能下降。** H100 有 6 例、A100 有 6 例的首选 DockQ 下降超过 0.05。两张卡的 12UB 在相同轮数和步数下已明显失分。H100 的 9WC7 和 A100 的 9XTH 则在自适应停步后大幅下降。详见[逐档分数](BENCHMARKS.md#when-did-the-losses-appear)。

![按输入长度对比原始 cf-cuda 和默认配置的推理时间](benchmarks/figures/runtime.png)

![首选 DockQ 高于各个阈值的实际比例](benchmarks/figures/dockq.png)

### 从 GitHub 重新编译与定稿 SIF 对照

从 [819ee6c8](https://github.com/fc-jian/colabfold-cuda/commit/819ee6c8acbe07f9958f3f0cfc2e4ee5638c6ecf) 重新递归克隆，在每种卡上用 CUDA 12.6.77 按下文单独编译。每张卡新测 8 例，源码版与 v8 保持默认参数，在同一物理卡顺序执行。比值大于 1 表示源码版更快。每例比较 25 份结构、25 份置信度摘要、25 份完整置信度和 5 份排名表。

| GPU | SIF → 源码总秒数 | SIF / 源码 | 相同文件 | 相同首选 | 最大 DockQ 绝对差 |
|---|---:|---:|---:|---:|---:|
| H100 80 GB | 541.11 → 535.95 | 1.010× | 640/640 | 8/8 | 0 |
| A100 80 GB | 1,115.96 → 1,112.70 | 1.003× | 640/640 | 8/8 | 0 |

[预算分解图](benchmarks/figures/budget.png) · [逐例基准](benchmarks/cases.csv) · [四种预算](benchmarks/budgets.csv) · [同卡复核](benchmarks/paired.csv)

## 构建

以下独立构建只用于单张 H100 或 A100 上的 OpenDDE v2。RTX、其他模型和完整 SIF 请使用[通用引擎与打包说明](sif/README.md#build-the-image)。

在 Linux x86-64 上使用 Git、GNU patch、Python 3.9 以上、兼容 CUDA 的 C++17 编译器和完整 CUDA Toolkit。运行需要相应的 NVIDIA 驱动、cuBLAS 和 libzstd。两套引擎已在 WSL 的 Ubuntu 22.04 上使用 CUDA 13.2 和 GCC 11 编译、链接，并经 `cuobjdump` 核对设备代码。上面的实机推理对照使用 Linux 下的 CUDA 12.6.77 构建。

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

- 使用 OpenDDE v2 默认设置时，每个种子自动执行 8–20 轮主干。全局和跨链距离的 RMS 变化连续两次均低于 0.35 Å 时停步。扩散保留原 200 步网格的前 121 次随机更新，将尾段缩至 23 步。
- `--min-cycle=N --max-cycle=N` 固定为 N 轮，保留 144 步扩散。仅设置 `--steps=M` 仍自适应执行 8–20 轮。
- `--min-cycle=20 --max-cycle=20 --steps=200` 可匹配原版计算轮数，仍使用优化内核和混合精度。复测原版基线请使用上游 `./cf-af3` 指定 `--model=opendde_v2`，对齐种子、采样数、MSA 上限和输入。
- H100 在 36 个块上使用 FP8，配合 TMA、WGMMA、长序列 Triangle Attention 和残差融合。A100 在 47 个块上使用 INT8，按形状选择 48 或 64 键宽。两种策略均包含出向投影。

## 5 × 5 推理与显存策略

下面是 H100/A100 独立构建的启动器示例。使用 SIF 时请运行 `"$REL/run5x5.py"`。此处以展开前 600 个 token 为例。请填写输入实际 token 数，并指定尚未存在的工作目录。

```bash
python3 opendde-v2/run5x5.py job.json results-600 \
  --tokens 600 --weights "$WEIGHTS" --ccd "$CCD"
```

程序会根据长度、结构展开长度和显存选择工作区及采样批量。长输入或显存紧张时按种子启动独立进程，释放上一个种子的图缓存。运行结束会校验 25 个候选、预算和精度掩码，并把首选结构路径、计时和调度信息写入 `results-600/result.json`。加 `--prepare-only` 可以离线预览输入和命令，实际分批取决于运行时的显存。

脚本接受 2–1,024 个 token，历史完整复合物 5 × 5 测试最长为 911 个 token。显存策略可降低 OOM 风险。长序列优先使用 80 GB 卡，并核对[分批阈值和验证范围](BENCHMARKS.md#memory-policy)。
