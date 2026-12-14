# cf-cuda-od2-fast-x64-cu12 10.0

[Native build](../../README.md) · [Dispatch code](dispatch.cpp) · [Validation](#validation) · [Historical v9 results](#historical-v9-validation)

The image contains optimized, portable and original engines for Linux x86-64. Supply the weights, CCD, inline inputs and a compatible NVIDIA driver separately. Check `--info` for version `10.0`. The previous version uses the same filename and a different interface.

| Requested model | Minimum cycle | Maximum cycle | Diffusion steps | Engine |
|---|---:|---:|---:|---|
| OpenDDE v2, including an omitted model | 8 | 20 | 144 | Optimized on one visible A100 or H100, portable on other supported GPUs |
| `--model=mol1` | 20 | 20 | 144 | Portable |
| Other supported models, including `--model=protenix2` | 10 | 10 | 200 | Portable |

## Cycle and sampler controls

Each cycle includes one trunk pass. The first pass counts as 1, including for Chai-1. Set `--min-cycle` and `--max-cycle` to the same positive integer to disable stopping. When only one bound is given, the other keeps its default unless needed to make a valid interval. The range is 1–1,024. The launchers reject reversed explicit bounds and the old extra-recycle flags. Changing `--steps` alone leaves the cycle policy intact.

With a variable interval, convergence requires two consecutive changes below 0.35 Å. This requires at least three observations. OpenDDE v2 and Mol-1 use both global and cross-chain RMS changes on eligible dense inputs. The portable engine uses the upstream distogram change on other models or layouts. With no convergence the final pass is the upper bound. For OpenDDE v2 and Mol-1 the 144-step schedule preserves the first 121 stochastic updates of the 200-step grid and selects 23 tail updates. A 128-step option retains 7 tail updates. Other counts and custom sampler settings follow the native sampler.

The SM80 build covers SM8x, including RTX 3090. SM90a targets SM90. The portable engine retains native projection precision. It can select tiled triangle attention for compatible 256, 320, 448 and 512 channel tensors. The [layout checks](../portable/adapt.py) restrict new kernels to compatible shapes and masks. The optimized OpenDDE v2 engines retain 36 FP8 blocks on H100 or 47 INT8 blocks on A100. Force the portable path with `--portable`. The explicit `--original` path preserves upstream defaults, requires a named model for cycle overrides and accepts fixed counts only. Keep model and budget settings on the worker for resident jobs. Use one visible GPU for these measurements.

## Using an existing release

Set `REL` to the directory containing the SIF and its matching `run5x5.py`. Use an allocated GPU and retain the scheduler's `CUDA_VISIBLE_DEVICES`. For a workstation with one chosen card, set it to that device index. Use the environment prefix matching your runtime.

```bash
cd "$REL"
sha256sum -c FILES.sha256
if command -v singularity >/dev/null 2>&1; then
  RT=singularity
  export SINGULARITYENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
else
  RT=apptainer
  export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
fi
"$RT" run --nv --cleanenv cf-cuda-od2-fast-x64-cu12.sif --model=opendde_v2 --show-target
"$RT" run --nv --cleanenv cf-cuda-od2-fast-x64-cu12.sif --model=mol1 --show-target
"$RT" run cf-cuda-od2-fast-x64-cu12.sif --info
```

Look at `route` in the JSON response. An A100 and a 3090 both report `target=sm80`. Only the A100 can select the optimized INT8 path.

Supply an AF3 input with inline data, the unexpanded token count, a prepared read-only weights directory and the CCD file. The bundled runner uses the Python standard library, starts from a new work directory, and checks all five seeds (101–105) with five candidates each.

```bash
python3 "$REL/run5x5.py" "$INPUT_JSON" "$WORK" \
  --tokens "$TOKENS" --weights "$WEIGHTS" --ccd "$CCD" \
  --model opendde_v2
```

Use a fresh work directory for each run. Example arguments for the bundled 5 × 5 runner are shown below. For direct invocation inside the SIF, pass the model in the form `--model=NAME`.

| Purpose | Arguments to add to `run5x5.py` |
|---|---|
| OpenDDE v2 default | `--model opendde_v2 --max-msa 1280` |
| Keep the default adaptive interval and use 200 steps | `--model opendde_v2 --steps 200 --max-msa 1280` |
| Fixed 20 passes, compressed schedule | `--model opendde_v2 --min-cycle 20 --max-cycle 20 --max-msa 1280` |
| Match the original study's counts | `--model opendde_v2 --min-cycle 20 --max-cycle 20 --steps 200 --max-msa 1280` |
| Use the original binary for that control | `--original --model opendde_v2 --min-cycle 20 --max-cycle 20 --steps 200 --max-msa 1280` |
| Mol-1 default | `--model mol1 --max-msa 1024` |
| Explicit interval for Protenix v2 | `--model protenix2 --min-cycle 6 --max-cycle 10 --max-msa 1024` |

The runner checks the image hash, saves commands, verifies the route, pass and step counts and records the top-ranked output in `result.json`. See `route.phases` for the five actual pass counts. `--prepare-only` skips GPU discovery. The runner uses the portable path outside the tuned 2–1,024 token interval and can isolate seeds under memory pressure. Model and VRAM limits still apply. An error never triggers a silent reduction in candidate count.

## Build the image

Start from a recursive checkout as in the [native instructions](../../README.md#build). Use CUDA 12.6 with static cudart, a compatible C++17 compiler, Python 3.9+, GNU patch, SquashFS tools and SingularityCE or Apptainer. Set `ORIGINAL_SIF` to the original cf-cuda image with SHA-256 `e68af37da2007cf6b9b6de9a765ae2d947d3e96b3cec50555b2d11a436b71bd9`. Its two original binaries and userspace are preserved. Choose a new output directory.

```bash
export CUDA_HOME=/usr/local/cuda-12.6
python3 opendde-v2/build.py --arch both --verify
for arch in sm80 sm90a; do
  python3 opendde-v2/portable/build.py --arch "$arch"
done
python3 opendde-v2/sif/build_sif.py --original "$ORIGINAL_SIF" \
  --engines opendde-v2/build --output ./release
(cd release && sha256sum -c FILES.sha256)
```

The portable builds also work independently of the SIF. Run `opendde-v2/build/portable-sm80` or `opendde-v2/build/portable-sm90a` with `--model=NAME`, the same cycle bounds, native input and output flags, and matching model data. Image selection flags such as `--show-target` and `--original` belong to the SIF dispatcher. Use the [host tests](../tests/) and `--prepare-only` on each build to check source preparation without a GPU.

## Validation

The tested version 10.0 image has SHA-256 `59eb662173abe784d8a483e993406a2888902e1ab9e7bea992e9cbaddc3e9144`. Its build checks all six binaries and 297 device and argument combinations. Simulated dispatch checks do not establish hardware support.

See [GPU results, protocol and individual changes](validation-v10.md) and [per-run measurements](validation-v10.csv) for this build.

## Historical v9 validation

The tested v9 image has SHA-256 `50b6656daea60f5e76b0b02bc3186553ca2976eccdbbf91de04c4370c79df77a`. Host tests cover device and model selection, original mode, argument preservation and conflicting options. The 158 dispatch checks include simulated devices and require no GPU.

For each hardware comparison the two images run sequentially on the same physical card. Each pair compares 25 structures, 25 confidence summaries, 25 full confidence files and 5 ranking CSVs by SHA-256. The top candidate uses the full-precision ranking score and DockQ 2.1.3. Times cover the inference process from container launch through exit, including loading and output writes. Image verification, input preparation, route queries and scoring run separately. Timings can fluctuate even with identical binaries.

The original-engine comparisons use 20 trunk passes, 200 diffusion steps and MSA settings of 1,280 for OpenDDE v2 or 1,024 for Mol-1 and Protenix v2. These are compatibility checks on a small number of inputs. They do not establish a speed advantage or test every upstream model, device, or input length.

### Paired image results

All 1,440 files across 18 pairs matched byte for byte. Every pair selected the same top-ranked candidate with the same DockQ. The optimized path on A100 and H100 uses the unmodified v8 image as its control. The forced rows use --original. Other comparisons use the original cf-cuda image.

| GPU | Model | Input / tokens | Control | Pairs | Total seconds, control → v9 | Control / v9 | Top-1 DockQ, both | v9 peak MiB |
|---|---|---|---|---:|---:|---:|---:|---:|
| A100 80 GB | Mol-1 | 9HO4 / 236 | original | 4 | 244.67 → 247.01 | 0.991× | 0.95816 | 12,467 |
| A100 80 GB | OpenDDE v2 | 9HO4 / 236 | original (forced) | 1 | 51.30 → 50.57 | 1.014× | 0.93827 | 10,625 |
| A100 80 GB | OpenDDE v2 | 9HO4 / 236 | v8 | 1 | 24.95 → 24.74 | 1.009× | 0.93579 | 10,401 |
| A100 80 GB | Protenix v2 | 9HO4 / 236 | original | 1 | 30.21 → 27.67 | 1.092× | 0.97062 | 9,935 |
| H100 80 GB | Mol-1 | 9HO4 / 236 | original | 1 | 22.92 → 23.08 | 0.993× | 0.95810 | 12,620 |
| H100 80 GB | OpenDDE v2 | 9HO4 / 236 | original (forced) | 1 | 27.77 → 27.77 | 1.000× | 0.93837 | 10,808 |
| H100 80 GB | OpenDDE v2 | 9HO4 / 236 | v8 | 1 | 14.65 → 13.07 | 1.121× | 0.93479 | 10,714 |
| H100 80 GB | Protenix v2 | 9HO4 / 236 | original | 1 | 18.53 → 15.97 | 1.160× | 0.97738 | 10,120 |
| RTX 3090 24 GB | Mol-1 | 9HO4 / 236 | original | 2 | 196.50 → 197.00 | 0.997× | 0.95806 | 12,305 |
| RTX 3090 24 GB | OpenDDE v2 | 9HO4 / 236 | original | 2 | 267.34 → 269.65 | 0.991× | 0.93815 | 10,463 |
| RTX 3090 24 GB | OpenDDE v2 | 9XTH / 466 | original | 1 | 512.99 → 507.89 | 1.010× | 0.30633 | 17,755 |
| RTX 3090 24 GB | Protenix v2 | 9HO4 / 236 | original | 2 | 115.76 → 115.11 | 1.006× | 0.97727 | 9,771 |

The RTX 3090 ran 9HO4 in both orders and 9XTH once. Times are sums across pairs. A ratio below one means v9 took longer. Whole-device memory was sampled every 200 ms and can miss brief peaks. [Individual measurements](validation.csv) include both orders and in-engine timings.

**A100 Mol-1 load time**

On two nodes the first engine to run reported a long initial load, 72.0 seconds for v9 on one and 69.8 seconds for the original on the other. The second engine reported 1.0 second in each pair. We then reversed the order on both nodes. These repeat pairs totaled 87.70 seconds for original cf-cuda and 87.82 seconds for v9. The table retains all four pairs, including startup. The CSV sums trunk passes across all five seeds and lists diffusion steps per sample.
