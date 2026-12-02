# Twin Point Double Precision

A modular foundation for training, analyzing, and serving **FP64 (`float64`) Mixture-of-Experts (MoE)** language models paired with a **lossless speculative decoding server**.

## Why FP64 Compute?

1. **Zero Catastrophic Cancellation in Long Reductions**: Native C++20 kernels implement Neumaier compensated summation (`fp64_neumaier_sum`) and Ogita-Rump-Oishi `Dot2` error-free FMA transformations (`fp64_dot_compensated`) for ~106-bit intermediate dot-product accuracy.
2. **Exact Softmax & Speculative Rejection Sampling**: Compensated FP64 softmax keeps $|\sum_i p_i - 1| \lesssim 10^{-15}$, eliminating probability-sum drift and residual-distribution artifacts in speculative rejection sampling.
3. **High-Dynamic-Range MoE Routing & RoPE**: Router logits, auxiliary load-balancing loss, router z-loss, and long-context RoPE trigonometric frequencies run strictly in `float64` with `rms_norm_eps = 1e-12`.
4. **Finite-Difference Verifiable Training**: Includes an exact analytical backward pass across RMSNorm, Grouped-Query Attention, RoPE, SwiGLU, and Top-K MoE routing + shared experts, verified against central finite differences in FP64 (`rtol=1e-7`), plus a Neumaier-compensated `FP64AdamW` optimizer.

## Architecture

- **`csrc/fp64_kernels.cpp`** (`_libfp64_kernels.so`): C++20 AVX2+FMA (`_mm256_fmadd_pd`) kernels for blocked `gemm` / `gemm_nt`, Neumaier sum, `Dot2`, compensated RMSNorm, compensated Softmax, SwiGLU, and half-split RoPE.
- **`src/fp64_moe/backend.py` & `ops.py`**: `ctypes` native kernel bridge with automatic NumPy `float64` fallback and `FP64PrecisionTracker`.
- **`src/fp64_moe/cuda_backend.py`**: Optional Linux cuBLAS backend for FP64 and FP32 matrix products.
- **`src/fp64_moe/tpu_backend.py`**: Optional JAX backend for FP32 matrix products on Google Cloud TPUs.
- **`src/fp64_moe/attention.py` & `kv_cache.py`**: Grouped-Query Attention with FP64 RoPE, causal masking for multi-token verification, and pre-allocated `KVCache` with $O(1)$ rollback (`truncate`).
- **`src/fp64_moe/moe.py`**: Sparse Top-K MoE layer with DeepSeekMoE-style always-active shared experts, optional capacity-factor dropping, Switch load-balancing auxiliary loss, and router z-loss.
- **`src/fp64_moe/model.py` & `train.py`**: `FP64MoETransformer` with checkpoint save/load (`weights_fp64.npz` + `config.json`), `FP64AdamW`, and KL distillation loss (`compute_kl_distillation_loss`).
- **`src/fp64_moe/speculative.py`**: `SpeculativeDecoder` supporting greedy exact verification, stochastic rejection sampling (`temperature`, `top_k`, `top_p`), adaptive speculation depth ($\gamma$), and chunked streaming.
- **`src/fp64_moe/server.py`**: FastAPI + Uvicorn OpenAI-compatible server (`/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions`, `/v1/speculative/benchmark`, `/v1/metrics`) with SSE streaming.

## Quick Start

```bash
# Build C++20 AVX2/FMA FP64 kernels
make kernels

# Run full test suite
pytest -v

# Run end-to-end FP64 training + speculative decoding benchmark; saves a report under checkpoints/
python3 scripts/demo_benchmark.py

# Launch the speculative decoding server
fp64-moe serve --host 0.0.0.0 --port 8000 --preset tiny
```

`fp64-moe benchmark` also saves a timestamped JSON report in `checkpoints/` by default. Use `--results-dir` to select a different output folder.

### Google Colab

Upload [`train_and_benchmark.ipynb`](notebooks/train_and_benchmark.ipynb) through **File → Upload notebook** in Google Colab. To use an L4 or another NVIDIA GPU, select it under **Runtime → Change runtime type**. The install cell defaults to `auto` and verifies CUDA/cuBLAS matrix products when it detects a GPU. Select `cuda` to require the GPU or `cpu` to use NumPy. FP64 remains the default precision.

The install cell fetches a single Git snapshot. Enter a full Git commit SHA for reproducibility or set `source_path` to an uploaded and extracted source tree. Restart the runtime before changing the source revision. Resident FP32 training requires a source tree containing `src/fp64_moe/torch_training.py` and CUDA-enabled PyTorch 2.5 or newer. The FP32 form defaults to `auto`, which uses cuBLAS matrix products if the resident trainer is unavailable or its weights and optimizer state exceed free GPU memory. Select `resident` to require the PyTorch path or `matrix-only` to keep model state in system RAM.

The training cell estimates RAM before allocating either model. It reads uploaded TP4 windows directly from the packed file and maps a temporary token file for other inputs. Studio and Colab follow the same corpus tokenization rules, including preserving UTF-8 bytes in byte mode and approximating unsupported ITA2 characters as `?`. Set `validation_corpus_path` to use a separate corpus while training on all supplied training data. With no separate file, a positive validation interval holds out the tail of the supplied corpus or uses a separate passage for the demo. Validation scores up to 16 non-overlapping windows one at a time. The benchmark displays prefill, decoding, and end-to-end latency, checks each continuation against the same greedy reference, and lets you choose the decoding matrix backend independently of training. The export ZIP includes both checkpoints and a JSON report with source provenance, the selected backends, training throughput, and peak PyTorch GPU allocation when measured.

## Model Precision

FP64 is the default. The Python API, CLI, and Training Studio also support
FP32, mixed-precision FP16, four emulated low-bit modes, and packed INT4.

| Option | Parameters and KV cache | Training matrix products, gradients, and AdamW state |
| --- | --- | --- |
| `fp64` | float64 | float64 |
| `fp32` | float32 | float32 |
| `fp16` | float16 | float32 |
| `fp8` | Scaled E4M3FN values in FP32 buffers | float32 |
| `fp4` | Scaled E2M1 values in FP32 buffers | float32 |
| `int4` (`4` on the CLI) | Two signed INT4 values per byte plus an FP32 peak per vector | INT4 operands, INT32 accumulators, packed INT4 gradients and AdamW state |
| `int2` (`2` on the CLI) | Four signed levels in FP32 buffers | float32 |
| `int1` (`1` on the CLI) | Two signed levels in FP32 buffers | float32 |

The emulated formats round weights per row and KV values per token and head.
INT2 uses levels of ±1 and ±⅓ times the row's peak magnitude. INT1 uses ± the
peak magnitude. Empty or all-zero vectors stay zero. Low-bit training uses
straight-through gradients for rounding. The FP32 buffers and checkpoint
arrays use four bytes per value, so emulation does not deliver packed storage
or native low-bit acceleration.

INT4 training uses a native CPU kernel for forward and backward matrix products.
It reads two signed four-bit operands from packed buffers and accumulates their
products in INT32. For each dot product, FP32 row scales restore its magnitude.
Softmax, normalization, nonlinearities, residuals, and the elementwise AdamW
update use FP32 working arithmetic.

Weights, completed gradients, and AdamW's first moment, second moment, and
rounding residuals are packed at two values per byte with an FP32 peak per row.
The second moment uses unsigned logarithmic levels to preserve small positive
values. Updates carry the rounding residual in packed form across steps. The
optimizer keeps no FP32 master copy of the weights.

Run `make kernels` to compile the packed CPU kernel. `fp64-moe info --precision int4`
reports its availability as `int4_cpu_kernel`. The portable fallback uses the same
INT4 operands and INT32 accumulation. INT4 inference uses the packed checkpoint
and KV cache with FP32 matrix products. Speculative sampling and rejection
probabilities use FP64 in all modes.

```bash
fp64-moe init-checkpoint --out-dir checkpoints/fp32 --precision fp32
fp64-moe benchmark --precision fp8
fp64-moe serve --target-ckpt checkpoints/fp32/target --precision int2
```

In Python, pass `precision="fp32"` to `ModelConfig` or a preset such as
`ModelConfig.tiny_target(precision="fp32")`. Checkpoints store their precision in
`config.json`. Older checkpoints default to FP64. Supply `--precision` or
`load_checkpoint(path, precision="fp16")` to convert checkpoint weights on load.

## Toki Pona 4-bit encoding

TP4 supports all 14 standard Latin Toki Pona letters plus space, period, comma,
and newline. Each letter and space takes one 4-bit token. Period, comma, and newline
take two. Encoding folds ASCII uppercase letters to lowercase and normalizes CRLF
and CR to LF. Other characters raise an error.
[Toki Pona alphabet](https://www.tokipona.org/pu_Pasi.pdf#page=15)

```bash
fp64-moe pack-tp4 story.txt more.txt -o corpus.tp4
fp64-moe unpack-tp4 corpus.tp4 > corpus.txt
fp64-moe train-gui
```

In Training Studio, select **Direct corpus** and choose `corpus.tp4`. Studio sets
**Text encoding** to **toki-pona**. Set **Precision** to **int4** to train in that
precision. Through **Input Data**, Studio can mix TP4 files with Toki Pona text, export or append
TP4 corpora, and train on its built-in Toki Pona sample. When a single TP4 file
is the training input, Studio indexes its frames and reads token windows directly
from the original packed file. Text encoding and model precision can also be selected independently.

```bash
fp64-moe serve --target-ckpt /path/to/studio/checkpoint
fp64-moe benchmark --tokenizer toki-pona --precision int4 --prompt "toki pona li"
```

The server reads both choices from a saved checkpoint. Use Toki Pona prompts in
the completions and chat endpoints, including when streaming. Generation uses
the request's token budget and the model context limit because TP4 has no
dedicated BOS, EOS, or padding ID. An empty prompt is seeded with space.
The token budget counts nibbles. The text decoder skips reserved punctuation
escapes and a trailing escape if the model produces them.

### TP4 version 1 file format

A `.tp4` file contains one or more consecutive frames. Each frame starts with
the bytes `54 50 34 01` and an unsigned 64-bit big-endian count of code nibbles.
The payload holds `ceil(count / 2)` bytes, high nibble first. An odd count leaves
a zero low nibble in the final byte. Each frame starts in the direct alphabet.

| Codes (hex) | Meaning |
| --- | --- |
| `0`–`D` | `a e i j k l m n o p s t u w`, in code order |
| `E` | ASCII space |
| `F 0` | Period |
| `F 1` | Comma |
| `F 2` | LF |
| `F 3`–`F F` | Reserved |

For example, `a.\n` has the five nibbles `0 F 0 F 2` and the three payload
bytes `0F 0F 20`. Frame boundaries add no characters. Corpus append writes
an LF separator before the new text. A frame must end on a complete character.

## GPU and TPU acceleration

| Hardware | Matrix compute | Runtime |
| --- | --- | --- |
| CPU | FP64, FP32 | NumPy and optional native CPU kernels |
| G4 (RTX PRO 6000 Blackwell) | FP64, FP32 | CUDA 12.8 or newer |
| A100, L4, T4, H100 | FP64, FP32 | CUDA 12 or 13 with a compatible driver |
| TPU v5e-1, v6e-1 | FP32 | JAX with libtpu |

FP64 is the default. On a TPU runtime, pass `--precision fp32` to accelerate model matrix products, or set `precision="fp32"` in a Python model config. The model's other lower-precision modes also use the FP32 path. FP64 models stay on the CPU when only a TPU is selected. The [Google Cloud GPU list](https://docs.cloud.google.com/compute/docs/gpus), [NVIDIA CUDA architecture matrix](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html), and [JAX precision guide](https://docs.jax.dev/en/latest/201/precision.html) describe the hardware and runtime requirements.

### NVIDIA GPUs on Linux

Select a GPU runtime with CUDA and cuBLAS shared libraries. Twin Point checks the Linux dynamic loader, the default CUDA toolkit directory, and NVIDIA wheels installed in the Python environment. For other library directories, set `LD_LIBRARY_PATH` before launching Python.

```bash
# Adjust the path if the libraries are installed elsewhere.
export LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export FP64_MOE_CUDA_DEVICE=0
# Or enable multiple GPUs for data/batch-parallel cuBLAS products:
# export FP64_MOE_CUDA_DEVICES=0,1   # or "all"
fp64-moe info
fp64-moe benchmark --preset tiny --precision fp32
# Or select GPUs directly on the CLI:
# fp64-moe benchmark --preset tiny --cuda-devices 0,1
```

`cuda_device` and `cuda_devices` are indexed after `CUDA_VISIBLE_DEVICES`. When multiple CUDA devices are configured via `FP64_MOE_CUDA_DEVICES` or `--cuda-devices`, `MultiCudaGemm` splits batched and large matrix products concurrently across GPUs (controlled by `FP64_MOE_CUDA_SPLIT_MIN_FLOPS`, default `1000000`). For resident FP32 PyTorch training, `FP32DeviceTrainer` supports multi-GPU data parallelism via `devices="auto"` or `devices=["cuda:0", "cuda:1"]`, as well as `torch.distributed` (`torchrun`) process groups. The backend also tries CUDA 11 for older hardware such as the Tesla K80 with CUDA 11.4 and the R470 driver. It loads the installed libraries directly and works without `nvcc` or a Python GPU package. [NVIDIA R470 release notes](https://docs.nvidia.com/datacenter/tesla/tesla-release-notes-470-82-00/index.html)

### Google Cloud TPUs

On a v5e-1 or v6e-1 runtime, install the TPU extra from the repository root. The device index refers to the local devices reported by JAX. [JAX installation guide](https://docs.jax.dev/en/latest/installation.html#google-cloud-tpu)

```bash
python3 -m pip install '.[tpu]'
export FP64_MOE_TPU_DEVICE=0
fp64-moe info --precision fp32
fp64-moe benchmark --preset tiny --precision fp32
```

The backend requests JAX's highest FP32 matrix-product precision on TPU. When both device variables are set, FP32 products prefer TPU and FP64 products use CUDA if available.

### Check the active backend

`fp64-moe info` and the server's `/health` report `cuda_device`, `cuda_devices`, and `tpu_device`. An initialization failure appears in `cuda_error` or `tpu_error` and execution continues using the available backend. Set `FP64_MOE_DISABLE_NATIVE=1` to force NumPy.

Both accelerators handle projection, attention, and gradient matrix products. Parameters, KV caches, optimizer state, and speculative sampling live on the host. Each matrix product transfers its inputs and output, which can outweigh the compute gain on small workloads.

```bash
FP64_MOE_CUDA_DEVICE=0 python3 -m pytest -q tests/test_cuda_backend.py
FP64_MOE_TPU_DEVICE=0 python3 -m pytest -q tests/test_tpu_backend.py
```

## Question-answering benchmarks

`fp64-moe benchmark-qa` runs locally and prints a JSON report with scores on a 0–100 scale and prediction coverage. It saves a timestamped report in `checkpoints/` by default, plus generated answers when running with a checkpoint; set `--results-dir` to choose another folder. Download a labeled split from [QuAC](https://quac.ai/) or [TriviaQA](https://nlp.cs.washington.edu/triviaqa/).

```bash
# Generate and score a small QuAC run using a trained FP64 checkpoint
fp64-moe benchmark-qa quac --data val_v0.2.json \
  --target-ckpt checkpoints/target --limit 5 --save-predictions quac-answers.json

# Score saved predictions for TriviaQA's Wikipedia development split
fp64-moe benchmark-qa triviaqa --data triviaqa/qa/wikipedia-dev.json \
  --predictions triviaqa-answers.json

# Generate with the original TriviaQA evidence files
fp64-moe benchmark-qa triviaqa --data triviaqa/qa/wikipedia-dev.json \
  --target-ckpt checkpoints/target --evidence-dir triviaqa/evidence --limit 20
```

- **QuAC** reports filtered and unfiltered token F1, human equivalence by question and dialogue (HEQQ and HEQD), and unanswerable accuracy. The scorer accepts official dialogue JSONL and reports yes/no and follow-up accuracy when those labels are supplied. Generated turns use earlier model answers as dialogue history. A limit selects whole dialogues. [QuAC evaluation protocol](https://quac.ai/)
- **TriviaQA** reports normalized exact match and token F1 against the best accepted alias. Use a JSON object mapping IDs to answer strings. Wikipedia uses `QuestionId`, and Web uses `QuestionId--Filename` for each evidence document. Verified splits use their question and document flags. For reading comprehension, point `--evidence-dir` to the extracted directory containing `wikipedia/` and `web/`. Without this option, checkpoint generation answers from the question alone. A limit selects scoring examples, which are question/document pairs for Web. [TriviaQA evaluation protocol](https://github.com/mandarjoshi90/triviaqa#evaluation)

Checkpoint evaluation uses greedy decoding and reserves `--max-answer-tokens` (default 64) within the checkpoint's context window. Long inputs keep a prefix of the passage or evidence and, for QuAC, the newest complete dialogue turns that fit. The report counts prompts affected by truncation. Saved answers can be scored again with `--predictions` using the same data and limit.

## Python Training Studio

The cross-platform desktop studio is written in Python and uses Tk's native widgets. It runs on macOS, Windows, and Linux with Python 3.11+, Tk, and the project dependencies installed. Start it with `make studio`, `python3 -m fp64_moe.studio_ui`, or the installed `fp64-moe-studio` command. Choose checkpoint and settings folders in the **System** tab; the selections are remembered between launches. You can also set them at launch with `fp64-moe-studio --output-dir /path/to/checkpoints --settings-dir /path/to/settings` (or the same options after `train-gui`).

Open the **Benchmarks** tab to evaluate QuAC or TriviaQA. Choose a labeled dataset and either a predictions file or a checkpoint folder. A checkpoint saved during the current Studio session is also available through **Use latest training checkpoint**. The tab starts with a limit of five QuAC dialogues or TriviaQA examples. Clear the limit to evaluate the full split. Reports and generated answers are saved automatically in the selected checkpoint folder; the export buttons can also save copies elsewhere.

1. **Training data.** Use the built-in harbor story, paste up to 2 MiB of text, select **Direct corpus** to pick a single existing `.txt`, `.ita2`, or `.tp4` corpus, or open **Input Data** to add files and folders. Studio remembers the direct corpus path and sets **Text encoding** when you choose the file. Folders include supported files in their subfolders. The list is saved between launches, and removing an entry removes only its reference. Select **Use for training** to train on the combined corpus. Keep the source files available and unchanged until the run ends. **Pre-generate corpus** exports a UTF-8 `.txt` file in byte mode, a binary `.ita2` file in ITA2 mode, or a packed `.tp4` file in Toki Pona mode. The ITA2 file stores one 5-bit ITA2 code per byte (values 0–31), starts in Letters mode, and approximates characters when possible (for example, `é` becomes `E` and `—` becomes `-`). It uses `?` for characters without a supported approximation. Use **Direct corpus** to train from its codes, or add it through **Input Data** and select ITA2 to combine it with text files or other `.ita2` files.
2. **Model settings.** Choose Practice (189,504 parameters), Tiny (2,889,344 parameters), Small, Small Draft, Medium, Large, or Custom. The picker shows total and active parameters, layer count, and expert routing for each preset, plus suggested CPU core and RAM requirements. The RAM estimate includes model and optimizer state, training scratch space, and attention workspace based on the current context length and batch size. For long contexts, the NumPy training path processes attention in query blocks and recomputes their probabilities during backward to reduce peak memory. Packed INT4 training keeps the full query axis to preserve quantization. A GPU is optional. Custom lets you set model width, layer count, routed expert count, and experts selected per token. Adjust training steps, context length, batch size, learning rate, and seed as needed.
3. **Train.** Watch loss, throughput, and time spent importing, scanning, setting up the model, training, and validating. Use **Validation corpus…** to select a separate file outside the training inputs. It uses the selected text encoding. With no separate file, Studio holds out the tail of the training corpus. It evaluates up to 16 evenly spaced, non-overlapping windows. Leave **Validate every N steps** blank for automatic validation, or set a step interval. Studio always validates on the first and final steps of a completed run.
4. **Results.** Completed checkpoints are saved locally, and the studio can generate a continuation from a prompt.

To extend an existing corpus, select the new files or folders in **Input Data**, then choose **Append to corpus…**. Pick an existing UTF-8 `.txt` file in byte mode, a binary `.ita2` file in ITA2 mode, or a packed `.tp4` file in Toki Pona mode. Studio validates the destination before writing in place. If Studio exits during an append, retry the append to recover the destination before adding the selected sources.

Recursive input discovery skips the selected corpus destination and recognized Twin Point caches, checkpoint configs, and benchmark outputs. After generating or appending a corpus, **View corpus sources…** shows the resolved source paths in write order and lets you copy the list.

Studio imports these training sources locally.

Studio keeps extracted PDF text in a hidden `.pdf-text-cache` folder inside the selected checkpoint folder. This saves extraction time on later runs with the same source. You can delete that folder between runs to reclaim space. For image-only PDFs, Studio processes up to four OCR pages at once and preserves page order.

| Input | Formats and behavior |
| --- | --- |
| Documents and web | PDF, modern Word including DOCX, DOCM, DOTX and DOTM, HTML/XHTML, and OpenDocument text, slides, sheets, drawings, templates, and flat XML equivalents. SVG contributes its text elements. |
| Slides and spreadsheets | PowerPoint PPTX, PPTM, PPSX and POTX. Excel XLSX, XLSM, XLTX and XLTM contribute cached cell values. |
| Ebooks and messages | EPUB, FictionBook FB2/FBZ, EML, MBOX, and MHTML web archives. EPUB follows the book's reading order. Email contributes subjects and readable bodies. |
| Offline Wikipedia | Kiwix/openZIM archives (`.zim`). Install with `python3 -m pip install -e ".[zim]"`, then add the archive in **Input Data**. Studio reads HTML articles locally and skips redirect entries and media. It stages the extracted text on disk for training, so large archives need temporary space for the resulting corpus. |
| Text, code, and datasets | Plain text, Markdown, AsciiDoc, reStructuredText, LaTeX, CSV/TSV, JSON/JSON Lines, YAML, TOML, XML, SQL, logs, subtitles, and common programming languages. Jupyter notebooks contribute source and Markdown cells. Text files retain their delimiters and quoting, including names like `data.csv.gz` and `corpus.jsonl.xz`. Gzip, BZIP2, and XZ are supported for recognized text extensions. UTF-16 and UTF-32 text with a byte-order mark is converted to UTF-8. |
| Legacy Office and iWork | RTF, DOC/DOT, PPT/PPS/POT, PPSM/POTM, XLS/XLT/XLSB, WordPerfect, Microsoft Works, Pages, Keynote, and Numbers files that LibreOffice can open. Install [LibreOffice](https://www.libreoffice.org/download/download-libreoffice/) for these imports. Export unsupported iWork versions or folder-style packages from Apple’s app as DOCX, PPTX, or XLSX. |
| Other ebooks | DRM-free MOBI, AZW/AZW3/AZW4, PRC, LIT, LRF, and CHM. Install [Calibre](https://calibre-ebook.com/download) and make `ebook-convert` available to Studio. |
| Images with text | PNG, JPEG, TIFF, BMP, WebP, and GIF. Install [Tesseract](https://tesseract-ocr.github.io/) and add it to `PATH`. PDFs with no extractable text also use OCR when Poppler's `pdftoppm` is on `PATH`. For PDFs that mix text layers and scans, Studio uses the existing text layers. |
| Columnar datasets | Parquet, Arrow IPC, and Feather V2. Install with `python3 -m pip install -e ".[columnar]"`. Studio represents the data as one JSON object per row. |

The app trains locally. Completed runs save `config.json` and `weights_fp64.npz` under `~/.fp64-moe/checkpoints` by default. Studio preferences are saved under `~/.fp64-moe` unless you choose another settings folder. The desktop UI uses IBM Plex when installed, with a system font fallback. Its shell, forms, and buttons follow the [Carbon Gray 10 theme](https://www.carbondesignsystem.com/building-blocks/foundations/color/tokens).

## License

Licensed under the **GNU Affero General Public License v3.0** (`AGPL-3.0`). See [LICENSE](LICENSE) for full details.

