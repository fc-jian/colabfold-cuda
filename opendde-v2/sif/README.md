# cf-cuda-od2-fast-x64-cu12 with original-engine fallback

[Native build](../../README.md) · [Dispatch code](dispatch.cpp) · [Validation](#validation)

The default image is `cf-cuda-od2-fast-x64-cu12.sif`. The internal version is `9.0` and the paired measurements use the label `v9`. This rename leaves the tested SIF unchanged.

The image packages the existing v8 OpenDDE v2 engines alongside the original cf-af3 binaries. It chooses the engine **before** inference. Model weights, CCD, prepared alignments and a compatible NVIDIA driver are external. The native build in the repository root is independent of this optional packaging recipe.

| Request | Visible GPUs | Engine |
|---|---|---|
| `--model=opendde_v2` or omitted model | One A100 (8.0) or H100 (9.0) | v8, including its precision policy and adaptive schedule |
| OpenDDE v2 | RTX 3090 (8.6), another original-supported device, or multiple visible GPUs | Original cf-af3 with OpenDDE v2 |
| Any other explicit model | Within the original image's hardware coverage | Original cf-af3 with that model's options |
| `--original` | Within the original image's hardware coverage | Original command, including its own default model if none is specified |

The upstream image contains SM80 for compute capability 8.x and SM90a for 9.0. Forwarding a command preserves upstream model, input, driver, VRAM and multi-GPU limits. A requested model needs its own compatible checkpoint and inputs. Selecting a route cannot validate them. Server clients can run without a local GPU. Use `--original` on both ends of an original-engine resident session.

Use `--original --model=opendde_v2` to run the original OpenDDE v2 engine even on an A100 or H100. A request for `--recycles=19 --steps=200` alone keeps the optimized engine on supported hardware. The two paths can return different predictions. No failed run is retried, no samples are dropped and no model is substituted to fit memory.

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

For Mol-1 or Protenix v2, use `--model mol1` or `--model protenix2` and a fresh directory. For the original 20-pass, 200-step OpenDDE v2 benchmark, append `--original --recycles 19 --steps 200 --max-msa 1280`. The runner records `engine`, actual passes and steps, elapsed inference time and the top-ranked file in `result.json`. It sends token counts outside 2–1,024 to the original engine and can split long jobs by seed. Upstream limits still apply. `--prepare-only` skips GPU discovery and leaves the route unspecified.

Use `"$RT" run --nv --cleanenv --bind ... "$REL/cf-cuda-od2-fast-x64-cu12.sif" --model=NAME ...` for custom seeds or other [native options](../../af3/README.md). Native arguments use the equals sign. Mount input, output, CUDA cache, weights and CCD paths into the container.

## Repack from two pinned images

This recipe needs **both** input SIFs. The repository contains source only. Use Linux x86-64, Python 3.9+, a C++17 compiler, the CUDA 12.6 toolkit with static cudart, SquashFS tools, SingularityCE or Apptainer, and a new output directory. The two input images must match these SHA-256 digests.

| Input | SHA-256 |
|---|---|
| Original cf-cuda | `e68af37da2007cf6b9b6de9a765ae2d947d3e96b3cec50555b2d11a436b71bd9` |
| OpenDDE v2 v8 | `0e79f5ba648f09d84f139c1f2e3c4547c5adc8c6ecca3dcbea05566dd18977e0` |

From the repository root, use the following commands.

```bash
python3 -B opendde-v2/sif/test_dispatch.py
python3 -B opendde-v2/sif/build_sif.py \
  --original "$ORIGINAL_SIF" --v8 "$V8_SIF" \
  --cuda /usr/local/cuda-12.6 --output "$REL"
(cd "$REL" && sha256sum -c FILES.sha256)
```

Only the launcher is compiled. The packer checks the runtime libraries, the upstream revision, the dispatcher behavior and the SHA-256 of all four engines after unpacking the rebuilt SIF. The output includes a matching `run5x5.py` with the local image digest embedded. SIF metadata can change the image digest between builds. Keep each runner with its own image.

## Validation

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
