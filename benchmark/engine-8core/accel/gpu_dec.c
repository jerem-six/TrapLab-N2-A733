/* SPDX-License-Identifier: Apache-2.0 | Copyright 2026 TrapLab | TrapLab-N2-A733 */
/* GPU part of expert decoding: exact trellis decode of a block of rows, asynchronous. */
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include "n2e.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static const char *src=
"#ifndef DBG\n#define DBG 0\n#endif\nuint f(uint v,__constant uint*cb){v&=0xffff;if(DBG==1)return v;v^=v>>8;v=(v*0x88B5)&0xffff;v^=v>>7;v=(v*0xDB2D)&0xffff;v^=v>>9;if(DBG==2)return v;\n"
"uint e=cb[(v&1023)|((v>>14)<<10)];if(DBG==3)return e;uint n=((v>>10)&15)*0x00204081u&0x01010101u;uint m=(n<<8)-n;uint a=e^m;return ((a&0x7f7f7f7fu)+n)^(a&0x80808080u);}\n"
"#define ST(i) ({uint o=(i+1)*R;uint q=o>>5,s=o&31;uint h=q==0?A:q==1?B:C,l=q==0?B:q==1?C:0;(s?(h<<s)|(l>>(32-s)):h)>>16;})\n"
"uint sw(uint x){return (rotate(x,8u)&0x00ff00ffu)|(rotate(x,24u)&0xff00ff00u);}\n"
"#define BODY uint id=get_global_id(0),g=id%18,t=id/18;uint bs=t*18*R;uint A,B,C;\\\n"
"uint at=bs+g*R-2; if(id==0)at=0; uint wi=at>>2,k=(at&3)*8;uint w0=sw(p[wi]),w1=sw(p[wi+1]),w2=sw(p[wi+2]),w3=sw(p[wi+3]);\\\n"
"if(k){A=(w0<<k)|(w1>>(32-k));B=(w1<<k)|(w2>>(32-k));C=(w2<<k)|(w3>>(32-k));}else{A=w0;B=w1;C=w2;}\\\n"
"if(id==0){C=(B<<16)|(C>>16);B=(A<<16)|(B>>16);A=A>>16;}\\\n"
"if(g==0){__global const uchar*b=(__global const uchar*)p;uint z=bs+18*R-2;A=(A&0xffff)|((uint)b[z]<<24)|((uint)b[z+1]<<16);}\\\n"
"uint8 o=(uint8)(f(ST(0),cb),f(ST(1),cb),f(ST(2),cb),f(ST(3),cb),f(ST(4),cb),f(ST(5),cb),f(ST(6),cb),f(ST(7),cb));\n"
"__kernel void dec(__global const uint*p,__constant uint*cb,__global uint*out){BODY vstore8(o,id,out);}\n"
"__kernel void noout(__global const uint*p,__constant uint*cb,__global uint*out){BODY uint x=o.s0^o.s1^o.s2^o.s3^o.s4^o.s5^o.s6^o.s7; if(x==0x12345678u)out[0]=x;}\n";

enum { INB = 2304 * 4 * 144 + 64, OUTB = 2304 * 2304 };
static cl_context cx; static cl_command_queue q; static cl_mem in, out, tb; static cl_kernel ker[9];
static int state; static long jobs, rows_done; static double waited, busy_from; static void *mapped;
static void report(void) { fprintf(stderr, "GPU decode: %ld jobs, %ld rows, CPU waited %.3f s\n", jobs, rows_done, waited); }
static int fail(const char *w, int e) { fprintf(stderr, "GPU off: %s error %d\n", w, e); state = -1; return 0; }
static int init(const uint32_t *tab) {
    const char *v = getenv("N2_GPU"); cl_platform_id p; cl_device_id d; cl_int e;
    if (!v || !atoi(v)) { state = -1; return 0; }
    if ((e = clGetPlatformIDs(1, &p, 0)) || (e = clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &d, 0))) return fail("device", e);
    cx = clCreateContext(0, 1, &d, 0, 0, &e); if (e) return fail("context", e);
    q = clCreateCommandQueueWithProperties(cx, d, 0, &e); if (e) return fail("queue", e);
    in = clCreateBuffer(cx, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, INB, 0, &e); if (e) return fail("in", e);
    out = clCreateBuffer(cx, CL_MEM_ALLOC_HOST_PTR, OUTB, 0, &e); if (e) return fail("out", e);
    tb = clCreateBuffer(cx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 16384, (void *)(size_t)tab, &e); if (e) return fail("table", e);
    for (int r = 4; r <= 8; r++) {
        char o[64]; snprintf(o, 64, "-DR=%d -cl-std=CL3.0", r);
        cl_program pr = clCreateProgramWithSource(cx, 1, &src, 0, &e); if (e) return fail("program", e);
        if ((e = clBuildProgram(pr, 1, &d, o, 0, 0))) return fail("build", e);
        ker[r] = clCreateKernel(pr, "dec", &e); if (e) return fail("kernel", e);
        clSetKernelArg(ker[r], 0, sizeof in, &in); clSetKernelArg(ker[r], 1, sizeof tb, &tb); clSetKernelArg(ker[r], 2, sizeof out, &out);
    }
    atexit(report); state = 1; return 1;
}
int gpu_start(const uint32_t *tab, const uint8_t *p, int r, int rows, int tiles) {
    cl_int e; size_t bytes = (size_t)rows * tiles * r * 18, G = (size_t)rows * tiles * 18;
    if (!state) init(tab);
    if (state < 0) return 0;
    void *h = clEnqueueMapBuffer(q, in, 1, CL_MAP_WRITE_INVALIDATE_REGION, 0, bytes, 0, 0, 0, &e); if (e) return fail("map", e);
    memcpy(h, p, bytes); clEnqueueUnmapMemObject(q, in, h, 0, 0, 0);
    if ((e = clEnqueueNDRangeKernel(q, ker[r], 1, 0, &G, 0, 0, 0, 0))) return fail("run", e);
    clFlush(q); jobs++; rows_done += rows; return 1;
}
const uint8_t *gpu_wait(int rows, int cols) {
    cl_int e; double t = n2_now();
    mapped = clEnqueueMapBuffer(q, out, 1, CL_MAP_READ, 0, (size_t)rows * cols, 0, 0, 0, &e);
    if (e) n2_die("GPU decode failed: %d", (int)e);
    waited += n2_now() - t; return mapped;
}
void gpu_done(void) { clEnqueueUnmapMemObject(q, out, mapped, 0, 0, 0); }
