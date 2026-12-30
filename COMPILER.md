# Model compiler

`rt-compile` translates a source model into the resident asset directory and builds the native worker for its geometry. `rt-build` rebuilds the worker from an existing asset directory. This page covers the compiler; the top-level [README](README.md) covers the runtime.

```powershell
python -m pip install ".[compiler]"
rt-compile "path/to/model.gguf" --output .local/models/chat --activate
rt-chat
```

## Sources

| Source | Accepted input | Notes |
|---|---|---|
| GGUF file | `.gguf` with architectures `qwen35`, `qwen3`, or `llama` | The compiler extra installs `gguf>=0.19`, including the NVFP4 reader |
| Safetensors directory | `config.json` plus one or more `*.safetensors` shards | Uses the source `tokenizer.json` and chat template |

The adapters reject what the native graph cannot run:

- RoPE scaling other than `none` / `default` (`rope_scaling`, `rope_parameters`).
- Biased attention or MLP projections.
- A non-SiLU hidden activation.
- A recurrent layer whose value heads are not 128-dimensional or whose convolution is not four taps.
- Coefficient formats without a decoder.

GGUF tokenizers are translated to `tokenizer.json` when the tokenizer is byte-level BPE (`tokenizer.ggml.model = gpt2`) and its preprocessor is `qwen2`, `qwen35`, or `llama-bpe`. Other preprocessors need a safetensors source.

### NVFP4 GGUF

Use a separate output directory for the packed NVFP4 asset and pass its `optical_model.bin` to `rt-chat`.

```powershell
rt-compile "path/to/QwenPaw-Flash-9B-NVFP4.gguf" --output .local/models/qwenpaw-nvfp4
rt-chat --asset .local/models/qwenpaw-nvfp4/optical_model.bin --backend rt_function
```

GGML tensor type 40 holds 64 E2M1 weights in 36 bytes. Its first 32-bit word contains four UE4M3 scales, one per 16 weights. The other eight words contain the weight nibbles. The compiler accepts unit tensor-wide scales. It reads separate projection tensors as well as row-concatenated Q/K/V, recurrent QKV/gate, and recurrent beta/alpha.

The exported matrix descriptor uses type 168 for tiled NVFP4. Within each tile of up to 128 output rows, words are ordered by 64-column block, then by word within the block, then by row. A partial final tile uses its actual row count and adds no padding. The scale and value bits keep the size of the original payload. An independent input embedding uses row-major type 40 for single-token lookup. A tied embedding and output head share one tiled record.

## Commands

```text
rt-compile SOURCE [--output DIR] [--inspect] [--no-build] [--activate]
                  [--fp16] [--fp16-scope SCOPE]
                  [--backend {standard,rt_function,shader_tensor}]
                  [--rt-fusion {off,ray,hybrid}] [--rt-tree {direct,cached,geometric}] [--rt-ops LIST]
                  [--mantissa {shader,rt}] [--shader-fp16 | --no-shader-fp16]
                  [--optimize | --no-optimize]
rt-build DIR [--output DIR]
                  [--backend {standard,rt_function,shader_tensor}]
                  [--rt-fusion {off,ray,hybrid}] [--rt-tree {direct,cached,geometric}] [--rt-ops LIST]
                  [--mantissa {shader,rt}] [--shader-fp16 | --no-shader-fp16]
                  [--optimize | --no-optimize]
rt-build --clean [--keep N]
```

| Option | Effect |
|---|---|
| `--output DIR` | Asset directory. Defaults to `RT_HOME/models/<source name>`. An existing `optical_model.bin` in that directory aborts the run. |
| `--inspect` | Print the model specification as JSON and exit without writing assets. |
| `--no-build` | Export the asset directory and skip the native build. |
| `--activate` | Write `active_model.json` so `rt-chat` uses the new model by default. The directory is stored relative to `RT_HOME` (or the repository) when it lies inside one, so moving the workspace keeps the selection valid. |
| `--clean` | Remove cached workers and SPIR-V modules under `RT_HOME/build` and exit; takes no asset directory. |
| `--keep N` | With `--clean`, retain the `N` newest complete builds and the SPIR-V modules they reference. Defaults to `0`, clearing the cache. |
| `--fp16` | Decode the selected Q4_K, Q6_K, or NVFP4 coefficients to F16 at export time. |
| `--fp16-scope SCOPE` | Which tensors `--fp16` converts: `all` (default), `recurrent_ffn`, `ffn`, `ffn_word`, or `geometry`. |
| `--backend` | Select `standard`, `rt_function` or the llama.cpp-based `shader_tensor` worker. Use the same backend when starting chat. |
| `--rt-ops` | Compile [optional ray operators](CONFIGURATION.md#operator-selection) for optimized `rt_function` with `ray` fusion. Use `none` (default), `all` or a comma-separated subset. `qk` requires `--mantissa rt`. |
| `--rt-tree` | Select `direct`, `cached` (integer leaf buffer), or `geometric` (ray queries for leaf values and tree sums). Both cache modes require RT mantissas, `ray` fusion, shader FP16 off and optimization on. |
| `--mantissa` | Mantissa backend compiled into the worker: `shader` (default) or `rt` triangle intersections. |
| `--rt-fusion` | Select `off` (default), `ray` or `hybrid` for the `rt_function` worker. The two fused modes change rounding and may change the selected tokens. |
| `--shader-fp16` | Compile NVFP4 group inner products with shader FP16 arithmetic. Distinct from the export-time `--fp16` cast. |
| `--optimize` / `--no-optimize` | Enable the resident optimized path (default) or restore history BLAS micro-rays and eager vocabulary construction. |

Export runs the shape and format checks for the complete graph before it opens an output stream, then prints one progress line per layer.

`--fp16-scope geometry` converts selected attention projections, the gate/up/down matrices, and a separate LM head. With NVFP4 input, the default packed export enables geometry table lookup across output rows. A projection explicitly converted to F16 uses the generic coefficient decoder. A tied embedding and output head keep one packed payload.

## Asset directory

| File | Contents |
|---|---|
| `optical_model.bin` | `RTRES004` header, per-layer parameter table, norms, RoPE and attention parameters, recurrent constants |
| `geometry_weights.bin` | Packed coefficient payload per layer, addressed by word offset and format code |
| `vocabulary.bin` | `RTBASQ01` basis rows shared by the embedding and the LM Head |
| `coordinate_partition.bin` | `RTPART01` selectors: 256-coordinate blocks, two-coordinate packets, and their exact inverse |
| `model.json` | Model specification, tensor payload records with a per-tensor sample hash, coordinate partition descriptor, history quantization, parameter byte count |
| `tokenizer.json` | Byte-level BPE vocabulary and merges |
| `chat_template.jinja` | Chat template from the source or its `tokenizer_config.json` |
| `generation_config.json` | `eos_token_id` and `bos_token_id` |

## Model specification

`model.json` stores a `ModelSpec`: architecture, hidden and MLP widths, vocabulary size, layer types (`full` or `recurrent`), attention and KV head counts, head dimension, rotary dimension, RoPE theta, norm epsilon, attention gate, Q/K normalization, and the recurrent state heads. Its validation rejects:

- a head dimension that is odd or larger than 256;
- a hidden width, MLP width, or attention projection width that is not a multiple of 256;
- query heads that do not divide into the KV heads;
- a recurrent layer without 128-dimensional state heads;
- a history packet wider than one 128-thread packing group;
- an odd rotary dimension, or one larger than the head dimension.

The specification fingerprint (16 hex characters) seeds the build cache.

## Build

`rt-build` compiles the native worker for one asset directory; `rt-compile` does the same unless `--no-build` is given. The build:

1. writes `rt_model_config.h` and `rt_layer_map.hpp` from the specification defines;
2. compiles the shader set for the model, adding the prefill, ordered-detector, or split-local shaders only when the specification needs them, at Vulkan 1.2 or 1.3 and with `-Os` for the split-local and prefill-decode modules;
3. validates every module with `spirv-val`;
4. links the native C++ worker executable with a C++17 compiler.

Required tools:

| Tool | Default | Override |
|---|---|---|
| Shader compiler | `RT_HOME/tools/glslang/...` when present, otherwise `glslangValidator` | `RT_GLSLANG` |
| SPIR-V validator | `spirv-val` next to the shader compiler, otherwise `spirv-val` | `RT_SPIRV_VAL` |
| C++ compiler | `g++` | `CXX` |

Builds are cached in `RT_HOME/build/<key>`. A cached build is reused when the executable exists and its `complete` marker matches the key. The key covers the generated model configuration, native sources, the build script, glslang's vector-decode support, and the feature switches `RT_MANTISSA`, `RT_FUSION`, `RT_SHADER_FP16`, `RT_OPTIMIZE`, `RT_TREE`, `RT_OPS` and the Shader + Tensor Core backend selection. Select the same switches when starting `rt-chat`. Switching modes reuses the exported model. `rt-build --clean --keep N` removes older cached builds and the `RT_HOME/build/shader-cache` modules no retained build references. A build counts as complete only when its worker executable and a full 64-character key in `complete` are present; incomplete or legacy directories are removed even when kept. Entries that cannot be deleted, such as a worker still running on Windows, are left in place and reported under `skipped`; a linked `shader-cache` directory is not followed.

`rt-chat` resolves its default model when it starts: `RT_MODEL` first, then the directory recorded in `RT_HOME/active_model.json` while it still holds an export (`optical_model.bin`), otherwise the newest export among `RT_HOME/models/*/optical_model.bin`. An unreadable or stale activation record is ignored instead of failing the launch; `--asset` still overrides the result.

The geometric worker can store a Vulkan pipeline cache beside its executable. A matching driver, device, cache UUID and checksum allow later workers to reuse it. Missing or invalid files and read-only build directories fall back to pipeline creation. This cache contains driver binaries and is independent of conversation caching.

## Environment

Compiler-specific variables are listed here.

| Variable | Meaning |
|---|---|
| `RT_HOME` | Local data root for models, build cache, tools, and sessions. Defaults to `.local` beside the package. |
| `RT_MODEL` | Model directory that overrides the activated model. Without it, the active record or the newest local export is used. |
| `RT_GLSLANG` | Shader compiler path. |
| `RT_SPIRV_VAL` | SPIR-V validator path. |
| `CXX` | C++ compiler path. |

The build defaults are `RT_MANTISSA=shader`, `RT_FUSION=off`, `RT_TREE=direct`, `RT_OPS=none`, `RT_SHADER_FP16=0` and `RT_OPTIMIZE=1`. The earlier names `RT_MANTISSA_BACKEND`, `RT_FP16` and `RT_RESIDENT_OPTIMIZED` remain accepted.

## Errors

| Message | Cause |
|---|---|
| `Architecture ... needs an operator adapter` | Unsupported `model_type` or GGUF architecture |
| `... coefficient format ... needs a decoder` | Unsupported quantization |
| `... expected (a, b), got (c, d)` | Tensor shape does not match the specification |
| `A tokenizer.json is required in the source directory` | Safetensors source without a tokenizer |
| `Build tool ... is required` | Missing shader compiler, validator, or C++ compiler |
| `<dir> already contains a compiled model` | `--output` points at an existing asset directory |

## Continuous integration

`.github/workflows/check.yml` byte-compiles the package, runs `rt-compile --help`, `rt-build --help`, and `rt-chat --help`, and builds the distribution wheel on every push.
