/* SPDX-License-Identifier: Apache-2.0 | Copyright 2026 TrapLab | TrapLab-N2-A733 */
/* Output-layer rows 0..9727 on the NPU (int8 network, VIPLite). Returns raw row sums (before tanh); 0 if unavailable. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vip_lite.h>
enum { NI = 2304, NR = 9728 };
static vip_network net;
static vip_buffer buf[2];
static vip_buffer_create_params_t par[2];
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static float step(int i) { return par[i].quant_format == VIP_BUFFER_QUANTIZE_DYNAMIC_FIXED_POINT ? ldexpf(1, -par[i].quant_data.dfp.fixed_point_pos) : par[i].quant_data.affine.scale; }
static int zero(int i) { return par[i].quant_format == VIP_BUFFER_QUANTIZE_TF_ASYMM ? par[i].quant_data.affine.zeroPoint : 0; }
#define T(e) do { int s_ = (e); if (s_) { fprintf(stderr, "NPU unavailable: %s = %d\n", #e, s_); return 0; } } while (0)
static int open_net(void)
{
    const char *p = getenv("N2_NPU_FILE");
    T(vip_init());
    T(vip_create_network(p ? p : "head0.nb", 0, VIP_CREATE_NETWORK_FROM_FILE, &net));
    for (int i = 0; i < 2; ++i) {
        vip_status_e (*q)(vip_network, vip_uint32_t, vip_enum, void *) = (void *)(i ? vip_query_output : vip_query_input);
        T(q(net, 0, VIP_BUFFER_PROP_DATA_FORMAT, &par[i].data_format));
        T(q(net, 0, VIP_BUFFER_PROP_NUM_OF_DIMENSION, &par[i].num_of_dims));
        T(q(net, 0, VIP_BUFFER_PROP_SIZES_OF_DIMENSION, par[i].sizes));
        T(q(net, 0, VIP_BUFFER_PROP_QUANT_FORMAT, &par[i].quant_format));
        if (par[i].quant_format == VIP_BUFFER_QUANTIZE_DYNAMIC_FIXED_POINT) T(q(net, 0, VIP_BUFFER_PROP_FIXED_POINT_POS, &par[i].quant_data.dfp.fixed_point_pos));
        else { T(q(net, 0, VIP_BUFFER_PROP_TF_SCALE, &par[i].quant_data.affine.scale)); T(q(net, 0, VIP_BUFFER_PROP_TF_ZERO_POINT, &par[i].quant_data.affine.zeroPoint)); }
        size_t n = 1;
        for (unsigned d = 0; d < par[i].num_of_dims; ++d) n *= par[i].sizes[d];
        par[i].memory_type = VIP_BUFFER_MEMORY_TYPE_DEFAULT;
        T(vip_create_buffer(&par[i], sizeof par[i], &buf[i]));
        T(par[i].data_format != VIP_BUFFER_FORMAT_INT8 || n != (i ? NR : NI) || vip_get_buffer_size(buf[i]) != n);
        fprintf(stderr, "NPU %s step %g zero %d\n", i ? "out" : "in", step(i), zero(i));
    }
    T(vip_prepare_network(net)); T(vip_set_input(net, 0, buf[0])); T(vip_set_output(net, 0, buf[1]));
    return 1;
}
int n2_npu_head(const float *z, float *y, double *ms)
{
    static int state;               /* 0 new, 1 ready, -1 off */
    if (!state) state = open_net() ? 1 : -1;
    if (state < 0) return 0;
    const double t = now();
    int8_t *p = vip_map_buffer(buf[0]);
    for (int i = 0; i < NI; ++i) { int v = (int)lrintf(z[i] / step(0)) + zero(0); p[i] = (int8_t)(v < -128 ? -128 : v > 127 ? 127 : v); }
    T(vip_unmap_buffer(buf[0])); T(vip_flush_buffer(buf[0], VIP_BUFFER_OPER_TYPE_FLUSH));
    T(vip_run_network(net));
    T(vip_flush_buffer(buf[1], VIP_BUFFER_OPER_TYPE_INVALIDATE));
    p = vip_map_buffer(buf[1]);
    for (int i = 0; i < NR; ++i) y[i] = (p[i] - zero(1)) * step(1);
    T(vip_unmap_buffer(buf[1]));
    *ms = (now() - t) * 1e3;
    return 1;
}
