#ifndef COLOC_IO_GATE_SHM_H
#define COLOC_IO_GATE_SHM_H

#include <stdint.h>

/*
 * 64-byte cache-line aligned shared memory layout for NVMe I/O priority gating.
 * Shared between Python coordinator/vLLM KV tier (increments active_kv_reads
 * during urgent NVMe KV reads) and C helpers (uffd_daemon prefetch & merge_diff)
 * which yield briefly while active_kv_reads > 0.
 */
#define COLOC_IO_GATE_MAGIC 0x434F4C4F43494F32ULL /* "COLOCIO2" */
#define COLOC_IO_GATE_SIZE  64

typedef struct __attribute__((aligned(64))) {
    uint64_t magic;            /* offset 0  */
    volatile int32_t active_kv_reads; /* offset 8  */
    volatile int32_t version;  /* offset 12 */
    volatile uint64_t total_kv_reads; /* offset 16 */
    volatile uint64_t total_yields;   /* offset 24 */
    volatile uint64_t last_kv_ns;     /* offset 32 */
    uint8_t reserved[24];      /* offset 40..63 */
} coloc_io_gate_t;

_Static_assert(sizeof(coloc_io_gate_t) == COLOC_IO_GATE_SIZE,
               "coloc_io_gate_t must be exactly 64 bytes");

#endif /* COLOC_IO_GATE_SHM_H */
