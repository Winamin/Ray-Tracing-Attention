#ifndef RT_FUNCTION_LAYOUT_HPP
#define RT_FUNCTION_LAYOUT_HPP

// Scene construction, dispatch, and shaders share these geometry constants.
#define RT_PRODUCT_FIELD 4u
#define RT_PRODUCT_COORDINATES 3u
#define RT_PRODUCT_SCALE 32.0f
#define RT_PRODUCT_LEG (RT_PRODUCT_SCALE / 3.0f)
#define RT_HISTORY_PLANE_TRIANGLES 2u
#define RT_HISTORY_PLANE_STEP 4.0f
#define RT_FUNCTION_SCORE_SEGMENT 8u
#define RT_FUNCTION_DISPATCH_STRIDE 32768u
#define RT_NVFP4_COLUMN_TILE (2u * RT_NVFP4_BLOCK_COLUMNS)
// Vocabulary basis is split into 64 MiB storage-buffer chunks (128 chunks =
// 8 GiB) so each descriptor stays below mobile maxStorageBufferRange (128 MiB).
#define RT_BASIS_CHUNK_SHIFT 24u
#define RT_BASIS_CHUNKS 128u
#define RT_BASIS_CHUNK_WORDS (1u << RT_BASIS_CHUNK_SHIFT)

#endif
