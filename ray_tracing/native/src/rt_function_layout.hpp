#ifndef RT_FUNCTION_LAYOUT_HPP
#define RT_FUNCTION_LAYOUT_HPP

// Scene construction, dispatch, and shaders share these geometry constants.
// Eight planes per TLAS. The ray mask isolates one BLAS before traversal.
#define RT_PAIR_BANK_SIZE 8u
#define RT_PAIR_BANKS 128u
#define RT_PAIR_ROUTES (RT_PAIR_BANKS * RT_PAIR_BANK_SIZE)
#define RT_PAIR_LANES 128u
#define RT_PAIR_COLUMNS (2u * RT_PAIR_LANES)
// RT_FUSION is shared by the worker and all SPIR-V modules. Only the
// optional fused modes change the scalar equations used during inference.
#define RT_FUSION_RAY 1
#define RT_FUSION_HYBRID 2
#ifndef RT_GEOMETRIC_TREE
#define RT_GEOMETRIC_TREE 0
#endif
#ifndef RT_SHADER_TENSOR
#define RT_SHADER_TENSOR 0
#endif
// Each global word holds an E2M1 pair in its low half and a UE4M3
// scale in its high half. No per-matrix expansion of the weights.
#if RT_NVFP4_PLANES && RT_FUSION == RT_FUSION_RAY
#define RT_PAIR_CODE_WORDS 256
#else
#define RT_PAIR_CODE_WORDS 0
#endif
// One cached consumer uses eight adjacent leaves per lane (16 columns).
// The complete bank of 1024 physical planes is available in every mode.
#define RT_PAIR_CACHE_STAGE 4u
#define RT_PAIR_LOCAL_LEAVES 8u
// Cached-tree stages use otherwise unused pair-plane specializations.
#define RT_TREE_INIT 5u
#define RT_TREE_LEAVES 6u
#define RT_TREE_TILE 7u
#define RT_TREE_CHANNELS 32u
// The two consumers share one 6-bit digit row for multiplication by 12.
#define RT_TREE_TABLE_WORDS 64u
#define RT_TREE_DIGIT_FACTOR 12u
#define RT_TREE_SETUP_HITS (RT_TREE_TABLE_WORDS / 4u)
#define RT_TREE_ROUTES 128u
#if RT_FUSION
#define RT_PAIR_CHANNELS 2u
#define RT_PAIR_CACHE_ROUTES 512u
// One input pair has 8 scale fractions. For each fraction 16 tilted
// planes publish 48 nonzero-coefficient routes. Two horizontal planes
// handle the four single terms, including both relative sign choices.
#define RT_PAIR_LEAF_JOBS 144u
#define RT_PAIR_BUILD_BATCH 8u
// Each chart packs three 6-bit routes for the u, v and t coordinates.
// Bit 5 negates the second coefficient. The t route is always positive.
// Use nearby slopes for the positive outputs and separated slopes for
// the two differences so the 2x2 inverse is well conditioned.
#define RT_LEAF_CHART(u,v,t) ((u) | ((v) << 6u) | ((t) << 12u))
#define RT_LEAF_CHARTS \
    RT_LEAF_CHART( 7u,50u, 6u), RT_LEAF_CHART( 5u,42u, 4u), RT_LEAF_CHART(15u,60u, 3u), RT_LEAF_CHART(14u,43u, 2u), \
    RT_LEAF_CHART(23u,45u,22u), RT_LEAF_CHART(21u,58u,20u), RT_LEAF_CHART(31u,44u, 9u), RT_LEAF_CHART(30u,33u,29u), \
    RT_LEAF_CHART(39u,55u,13u), RT_LEAF_CHART(38u,54u,18u), RT_LEAF_CHART(37u,53u,26u), RT_LEAF_CHART(36u,52u,10u), \
    RT_LEAF_CHART(47u,63u,12u), RT_LEAF_CHART(35u,41u,28u), RT_LEAF_CHART(46u,62u, 1u), RT_LEAF_CHART(34u,61u,11u)
#else
#define RT_PAIR_CHANNELS 1u
#define RT_PAIR_CACHE_ROUTES RT_PAIR_ROUTES
#define RT_PAIR_LEAF_JOBS RT_PAIR_CACHE_ROUTES
#define RT_PAIR_BUILD_BATCH 1u
#endif
#define RT_PAIR_CHART_SCALE 64.0f
#define RT_PAIR_CHART_SHIFT 6
// Static code lookups share the otherwise sparse unit plane BLAS.
// Keep field 3 a single primitive for frequent scaled pairs and sums.
#define RT_LOOKUP_FIELD 1u
#define RT_COMPARE_FIRST 2u
#define RT_EMBED_FIRST (RT_COMPARE_FIRST + 2u * RT_OP_ARGMAX)
#define RT_TWO_SUM_FIELD 3u
#define RT_PRODUCT_FIELD 4u
#define RT_SWIGLU_FIELD 5u
#define RT_SIGMOID_FIELD 6u
#define RT_ENERGY_FIELD 7u
#define RT_SWIGLU_LIMIT 16.0f
#define RT_CHART_STEPS 1024
#define RT_PV_OP 8u
#define RT_HISTORY_OP 9u
#define RT_SOFTMAX_OP 10u
#define RT_PV_LANES 128u
#if RT_FUSION
// Eight adjacent pairs and sixteen consecutive positions.
#define RT_PV_WIDTH 8u
#define RT_PV_CHANNELS (2u * RT_PV_WIDTH)
#else
// Sixteen adjacent scalar values and eight consecutive positions.
#define RT_PV_WIDTH 16u
#define RT_PV_CHANNELS RT_PV_WIDTH
#endif
#ifndef RT_PRODUCT_COORDINATES
#define RT_PRODUCT_COORDINATES 2u
#endif
#define RT_PRODUCT_SCALE 32.0f
#define RT_PRODUCT_LEG (RT_PRODUCT_SCALE / 3.0f)
#define RT_HISTORY_PLANE_TRIANGLES 2u
#define RT_HISTORY_PLANE_STEP 4.0f
#define RT_FUNCTION_SCORE_SEGMENT 8u
#define RT_FUNCTION_DISPATCH_STRIDE 32768u
#define RT_NVFP4_COLUMN_TILE (2u * RT_NVFP4_BLOCK_COLUMNS)
// Pipeline specializations for grouped decode, separate from individual
// matrix consumers and the 2/4/8-token pipelines (stages 3 through 5).
#define RT_NVFP4_GROUP_PROJECT 6u
#define RT_NVFP4_GROUP_FINISH 7u
// Logical matrix selectors following the individual NVFP4 matrices 0..8.
#define RT_NVFP4_GROUP_ATTENTION 9u
#define RT_NVFP4_GROUP_MLP 10u
// Vocabulary basis is split into 64 MiB storage-buffer chunks (128 chunks =
// 8 GiB) so each descriptor stays below mobile maxStorageBufferRange (128 MiB).
#define RT_BASIS_CHUNK_SHIFT 24u
#define RT_BASIS_CHUNKS 128u
#define RT_BASIS_CHUNK_WORDS (1u << RT_BASIS_CHUNK_SHIFT)

#endif
