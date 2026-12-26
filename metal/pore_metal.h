#ifndef PORE_METAL_H
#define PORE_METAL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Return codes */
#define PORE_METAL_OK             0
#define PORE_METAL_ERR_INVALID    1
#define PORE_METAL_ERR_IO         2
#define PORE_METAL_ERR_NON_BINARY 3
#define PORE_METAL_ERR_DEVICE     4
#define PORE_METAL_ERR_RUNTIME    5

typedef struct {
    uint64_t foreground;
    uint64_t spanning;
    double   compile_ms;
    double   read_ms;
    double   gpu_ms;
    double   write_ms;
    uint32_t slabs;
    uint32_t depth;
} PoreMetalStats;

/* Eagerly initialize persistent MTLDevice + pipelines (optional; lazy-init automatic). */
int32_t pore_metal_init(void);

/* Returns a null-terminated UTF-8 string describing the last error (do not free). */
const char* pore_metal_last_error(void);

/*
 * Solve file-to-file on the persistent Apple Metal GPU context.
 *   depth == 0: automatic (whole-volume if within budget, else auto-slabbed).
 *   depth > 0:  explicit slab depth.
 *   out_stats:  optional (may be NULL).
 */
int32_t pore_metal_solve(
    const char* input_path,
    uint32_t Z,
    uint32_t Y,
    uint32_t X,
    const char* output_path,
    uint32_t depth,
    PoreMetalStats* out_stats
);

/*
 * Solve in-memory uint8 buffer -> uint8 buffer on the persistent Metal context.
 */
int32_t pore_metal_solve_buffer(
    const uint8_t* input,
    uint32_t Z,
    uint32_t Y,
    uint32_t X,
    uint8_t* output,
    uint32_t depth,
    PoreMetalStats* out_stats
);

/*
 * Solve bit-packed 1-bit file-to-file on the persistent Apple Metal GPU context.
 *   Input layout:  Z * Y * ((X + 63) / 64) little-endian uint64_t words.
 *   Output layout: same (Z, Y, W) layout; bit = 1 iff voxel belongs to a spanning pore network.
 *   out_stats:     optional (may be NULL).
 */
int32_t pore_metal_solve_bit(
    const char* input_path,
    uint32_t Z,
    uint32_t Y,
    uint32_t X,
    const char* output_path,
    PoreMetalStats* out_stats
);

/*
 * Solve in-memory bit-packed uint64_t buffer -> uint64_t buffer on the persistent Metal context.
 */
int32_t pore_metal_solve_bit_buffer(
    const uint64_t* input_u64,
    uint32_t Z,
    uint32_t Y,
    uint32_t X,
    uint64_t* output_u64,
    PoreMetalStats* out_stats
);

/*
 * Label a single Z-slab (slab_z, Y, X) on the Metal GPU for hybrid CPU+GPU slab scheduling.
 *
 * Writes 1-based compact boundary component IDs (0 = rock) into top_face_out[Y*X]
 * and bottom_face_out[Y*X], matching engine.py's Stitch convention.
 * If face_roots_out != NULL, stores canonical local voxel root for ID k at face_roots_out[k-1].
 * Pass face_roots_cap >= 2*Y*X (or >= *out_face_count) to guarantee sufficient space.
 */
int32_t pore_metal_label_slab(
    const uint8_t* slab_input,
    uint32_t slab_z,
    uint32_t Y,
    uint32_t X,
    uint32_t* top_face_out,
    uint32_t* bottom_face_out,
    uint32_t* face_roots_out,
    uint32_t  face_roots_cap,
    uint32_t* out_face_count,
    double*   out_gpu_ms
);

/*
 * Classify a single Z-slab (slab_z, Y, X) on the Metal GPU given the boundary roots
 * from pore_metal_label_slab and an accepted boolean lookup table (length face_count + 1,
 * where accepted[k] != 0 means 1-based boundary ID k belongs to a spanning cluster).
 */
int32_t pore_metal_classify_slab(
    const uint8_t*  slab_input,
    uint32_t slab_z,
    uint32_t Y,
    uint32_t X,
    const uint32_t* face_roots,
    const uint8_t*  accepted,
    uint32_t face_count,
    uint8_t* output,
    uint64_t* out_foreground,
    uint64_t* out_spanning,
    double*   out_gpu_ms
);

#ifdef __cplusplus
}
#endif

#endif /* PORE_METAL_H */
