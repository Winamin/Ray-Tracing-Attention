# Ray Tracing Attention

[简体中文](README.zh-CN.md) · [Quick start](#quick-start) · [Attention paper](docs/paper/Ray%20Tracing%20Attention.pdf) · [Experiment design](TESTING.md) · [Documentation](docs/README.md)

**Which parts of language model inference can run on RT Cores? When can the model reuse the results of a ray query?** This GPU-resident Vulkan prototype explores how model operators can reuse intersections. Attention shares scores across positions with identical quantized keys. Tiled NVFP4 projections share products across output channels and can use ray queries to read and sum those products at inference time. [Seven optional operators](#seven-optional-operators) extend the approach from token embedding through vocabulary selection.

![Six positions sharing three scores, NVFP4 digit products, geometric leaf lookup and paired ray sums](docs/images/rt_attention_trees.png)

[Vector figure](docs/images/rt_attention_trees.pdf) · [Figure source](docs/figures/research_figure_pipeline/generate_attention_trees.py) · [Full inference loop and shared product tables](docs/images/ray_tracing_attention_workflow.png)

Panel (a) shows attention in the `rt_function` backend with `ray` fusion. With the optional operators off, projections in (b) and QK share the digit products on the left. Only projections build the leaf tables on the right. In (c) and (d), orange and teal trace the high and low parts returned by the same hit.

## How identical keys share a score

In (a), six visible positions have key packets $A,B,A,C,B,A$. Suppose their three representative scores are $\ln 2,0,\ln 3$. Broadcasting the scores back to all six positions and applying softmax gives weights $(2,1,2,3,1,2)/11$. The query head computes three dot products. All three occurrences of $A$ contribute their own values $V_1,V_3,V_6$ to the output.

On a history write, a ray searches a bounding volume hierarchy (BVH) for candidates. The shader verifies each complete key packet word by word. On a read, the earliest visible member represents its class. For $n$ visible positions containing $k$ distinct packets, each query head computes $k$ dot products. If every key is distinct, all $n$ dot products are still needed.

Within the supported range, one triangle hit approximates both the exponential $E_j$ and its product $E_j d_j$ with a value block scale. By default the shader accumulates the denominator and weighted values. When the model has an output gate, a single intersection can combine normalization and gating.

## How Cached RT Tree shares products

**At startup**, 16 intersections generate 64 entries $T[j]=12j$. The shader splits a 24-bit significand into four 6-bit digits, looks up each digit and combines the shifted results to recover 12 times the significand. Projections and query–key dot products (QK) reuse these digit products.

**For each input row**, the projection pairs column $j$ with column $j+8$ in each 16-column NVFP4 group. Eight weight magnitudes per column and two relative signs give $8\times8\times2=128$ fixed-point results per pair. Each result is a leaf $L$. Output channels select leaves using their own weight codes.

## Online lookup and reduction with geometric leaves

`geometric` uses the same fixed-point formula, column pairs and slot indices as `cached`. The two modes differ in how they store, retrieve and sum the leaves.

| Stage | `cached` | `geometric` |
|---|---|---|
| Storage | One 32-bit integer per leaf | Split $L=8192h+\ell$ and encode both parts in one triangle |
| Online lookup | The shader reads the integer at the selected slot | Hit distance $t$ and barycentric coordinate $u$ yield both parts without a second lookup in an integer table |
| Within a group | The shader adds 8 signed integers | After 8 leaf hits, up to $4+2+1$ paired ray additions sum the high and low parts separately |
| Across groups and blocks | FP32 addition | The shader aligns significands, ray queries add the parts and the shader rounds the result |

**Geometric leaves change only the projection tree.** Shaders still build tables, select codes, check hits, restore scales and round results. The `--rt-ops` switch controls online QK and weighted value aggregation (PV) independently.

At width 2048, the integer leaf table takes 512 KiB per row. Triangle vertices take 4.5 MiB plus acceleration structures and build workspace. Projections on the same input row share a build, but each new row requires another build. Matrix shape, input range and workspace can trigger fallback paths.

## Seven optional operators

`--rt-tree` selects how projections store and reduce leaves. `--rt-ops` selects extra ray operations. It accepts `none` (default), `all` or a comma-separated subset. The operators share static geometry across tokens.

![Code pairs, inverse roots, logit ordering, paired products and reductions across seven model operators](docs/images/rt_operators.png)

[Vector figure](docs/images/rt_operators.pdf) · [Figure source](docs/figures/research_figure_pipeline/generate_rt_operators.py) · [Paper, Section 6](docs/paper/Ray%20Tracing%20Attention.pdf#page=8)

| Option | What a ray query supplies | What the shader handles |
|---|---|---|
| `embedding` | Two NVFP4 magnitudes from one of 64 static triangles | Fetch the token codes, restore signs and scales, handle other formats |
| `norm` | An inverse square root estimate from one ray per group per normalization | Reduce squares, refine once with Newton’s method, broadcast and scale |
| `rope` | Both sums for a rotated coordinate pair | Compute the phase, sine, cosine and products |
| `qk` | Online mantissa triples and paired score reductions | Round queries, select digits, align products and broadcast scores |
| `pv` | Scale two values and sum them on the two-plane path | Decode values, reduce the denominator and handle single-plane fallback |
| `state` | State decay, increments and additions, plus paired control projection products | Convolution, dot reductions, update coefficients and state I/O |
| `argmax` | Triangle identity selects the larger vocabulary logit | Encode ordered words and break ties by smaller token ID |

These operators require `--backend rt_function --rt-fusion ray --optimize`. The `qk` option also requires `--mantissa rt`. The `state` path bypasses some cooperative batch kernels. Extra queries can increase latency or change rounding. Ray counts alone cannot determine the share of time spent on RT Cores.

## Quick start

Run these commands in the directory containing `pyproject.toml`. You need Python 3.10+, a GPU and driver with Vulkan ray query support, the Vulkan SDK and a C++17 compiler. Put `glslangValidator`, `spirv-val` and `g++` on PATH. On Windows, use MinGW and the Vulkan loader.

Replace the example path with your model and choose a fresh export directory. With an activated model, run `rt-chat` directly. The default backend is `standard`.

```powershell
python -m pip install -e ".[compiler]"
rt-compile "path/to/Qwen3.5-2B-NVFP4.gguf" --output .local/models/chat --activate
rt-chat
```

The commands below select integer leaves, geometric leaves, and integer leaves with all seven extra operators, respectively. Replace `all` with `embedding,norm,rope` to enable only those three. The first run may compile a worker. `--no-cache` disables reply and state caching. The projection tree still uses its leaf cache.

```powershell
rt-chat --backend rt_function --mantissa rt --rt-fusion ray --rt-tree cached --no-shader-fp16 --optimize --no-cache
rt-chat --backend rt_function --mantissa rt --rt-fusion ray --rt-tree geometric --no-shader-fp16 --optimize --no-cache
rt-chat --backend rt_function --mantissa rt --rt-fusion ray --rt-tree cached --rt-ops all --no-shader-fp16 --optimize --no-cache
```

Selecting `--backend rt_function` alone defaults to `--mantissa shader --rt-fusion off`. To compute leaves by intersecting fixed coefficient planes, change `--rt-tree` to `direct` in any command above.

| Other comparisons | Computation |
|---|---|
| `--backend rt_function --mantissa rt --rt-fusion hybrid --no-shader-fp16` | RT Hybrid splits each 24-bit significand into 18 high and 6 low bits. One hit triples three high parts. The shader restores the low contributions, looks up products and reduces them. Keep the default `direct` setting. |
| `--backend shader_tensor` | Supported prefill projections use Vulkan cooperative matrices, which can use Tensor Cores on compatible NVIDIA GPUs. Single-token decoding uses shaders. |

[Model formats and export](COMPILER.md) · [Runtime options](CONFIGURATION.md) · [Correctness and experiment design](TESTING.md)

## Papers and implementation

- [Ray Tracing Attention](docs/paper/Ray%20Tracing%20Attention.pdf) presents mathematical operators for complete neural-network forward computation on RT Cores. Section 2 defines the operator interface. Sections 3–6 develop the arithmetic and show how the operators fit together. Sections 7–9 use causal attention as a worked example. Sections 10–11 discuss error propagation and execution costs.
- [Ray-Traced Product Tables for NVFP4 Projections](docs/paper/Ray-Traced%20Product%20Tables%20for%20NVFP4%20Projections.pdf) compares five inputs per ray with direct reads of two products from a static grid or a single triangle. These research paths remain separate from resident inference. The paper also maps the arithmetic already handled by ray queries in the resident runtime.
- [Key index](ray_tracing/native/shaders/resident_rt_function_key_index.comp) · [Digit table](ray_tracing/native/shaders/rt_digit_tables.glsl) · [Cached tree](ray_tracing/native/shaders/resident_rt_cached_tree.glsl) · [Geometric lookup and reduction](ray_tracing/native/shaders/rt_geometric_leaves.glsl) · [Native dispatch](ray_tracing/native/src/resident_rt_function_runtime.inl)
- [Embedding, normalization and rotation](ray_tracing/native/shaders/resident_rt_math.glsl) · [Paired scaling and logit selection](ray_tracing/native/shaders/rt_extended_ops.glsl) · [Dual sums](ray_tracing/native/shaders/rt_two_sums.glsl)
- [Paper sources and archive](docs/paper/README.md) · [Geometric arithmetic](docs/architecture/rt_function.md) · [Source map](docs/reference/file-map.md)

[Apache-2.0](LICENSE) · [Third-party declarations](THIRD_PARTY.md) · [NOTICE](NOTICE)
