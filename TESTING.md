# Correctness and experiment design

[Home](README.md) · [简体中文](TESTING.zh-CN.md) · [Operator map](README.md#seven-optional-operators) · [Paper and implementation](docs/paper/attention_sources.md)

The previous experiment suite has been retired. The numerical checks below exist today. The proposed experiments have no published results.

## Current correctness checks

[tests/test_rt_operators.py](tests/test_rt_operators.py) covers configuration parsing, all 64 embedding code pairs, inverse-root refinement and the ordered-word mapping for vocabulary comparisons. CI runs the checks that require no model.

```powershell
python -m unittest discover -s tests
```

Additional Vulkan checks are opt-in through `RT_TEST_MODEL` pointing to a local tiled NVFP4 model directory. They compare leaf representations at fixed operator settings, check embedding and vocabulary selection, and exercise a prefill batch boundary. Bitwise comparisons apply to specific inputs and paths. Enabling `all` can change rounding, so it need not match `none` bit for bit.

## Proposed experiments

**Research question.** With inputs and arithmetic rules controlled, how does each mechanism affect numerical results and total cost? Establish the actual dispatch and reference outputs before collecting latency. These are planned measurements, separate from the checks above.

| Question | Controls and interventions | Observations |
|---|---|---|
| When does key reuse help? | Hold the query, visible length and per-position values fixed. Use identical, clustered, interleaved and unique packets. Include ring wrap and representative expiry. | Visible positions, distinct keys, occupied eight-position segments, actual dot products, denominator and per-channel errors |
| How much does a row build cost? | Fix `rt_function`, `ray`, RT mantissas, FP32, optimization on and `--rt-ops none`. Vary only `direct`, `cached` and `geometric`. Include eligible and fallback shapes. | Table construction, acceleration structure build and synchronization, lookup, reduction, peak memory and full projection latency |
| Which operator changes the result? | On `cached` compare `none` to each single operator, then `qk,pv`, `embedding,norm,rope` and `all`. Repeat interactions on `geometric`. | First differing layer, maximum absolute and relative L2 errors, top token changes and the top-two logit margin |
| How do recurrent and attention layers differ? | Identify the actual layer type and feed identical token sequences. Use 7, 8 and 9 rows around cooperative dispatch and 31, 32 and 33 around the batch boundary. | State drift by step, layer latency, coverage and fallback reasons |
| Is there an end-to-end benefit? | Match the model, inputs and inference settings across the standard backend, supported cooperative matrices and the RT configurations above. | Cold start, warm prefill, time to first token, steady-state decode latency per step and peak memory |

### References and inputs

- Freeze the model digest, export settings, token IDs, generation policy and seed. Separate synthetic packets and natural prompts. Stratify by length and duplicate rate. Cover full history and ring windows.
- Decode the same quantized packets for a per-position CPU FP64 reference with the same eight-bit query rounding rule. Evaluate unrounded queries separately. Require exact discrete lookup and tie ordering. Report absolute and relative L2 errors for continuous values, using only absolute error when the reference norm is zero.
- Feed fixed continuation tokens for state comparisons. Report free generation separately with the first divergent token and its logit margin. Specify tolerances from primitive error bounds and input ranges in advance. Retain failures and fallbacks.

### Collection and publication

1. Record the revision, device, driver, power and clock conditions, model digest, build fingerprint, operator set, workspace, cache policy and actual dispatch. List unavailable backends.
2. Separate compilation, initialization, prefill and decode. Disable reply replay and fix context and generation lengths. After warmup, randomize paired trials on matched inputs. Predefine the sample count and stopping rule. Keep every raw sample.
3. Collect counters separately and use per-stage deltas. `geometric_leaf_hits` is included in `arithmetic_queries`. Ray counts do not establish RT Core time. Report unit utilization only when supported by hardware counters.
4. Report median and P95 latencies, paired differences with 95% confidence intervals, sample sizes and interval methods. Separate device, model, shape and fallback groups. Publish input manifests, raw records, failures and analysis scripts before updating the paper.
