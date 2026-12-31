/* SPDX-License-Identifier: Apache-2.0 | Copyright 2026 TrapLab | TrapLab-N2-A733 */
/* Default build: no GPU or NPU. The engine asks for them only when N2_GPU or N2_NPU is set, and carries on without. */
#include <stdint.h>
int gpu_start(const uint32_t *tab, const uint8_t *p, int r, int rows, int tiles) { (void)tab; (void)p; (void)r; (void)rows; (void)tiles; return 0; }
const uint8_t *gpu_wait(int rows, int cols) { (void)rows; (void)cols; return 0; }
void gpu_done(void) { }
int n2_npu_head(const float *z, float *y, double *ms) { (void)z; (void)y; (void)ms; return 0; }
