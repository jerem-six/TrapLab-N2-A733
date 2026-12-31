/* SPDX-License-Identifier: Apache-2.0 | Copyright 2026 TrapLab | TrapLab-N2-A733 */
/* See crew.h. Helpers take chunks from one counter, so a slow core simply takes fewer. A helper that wakes late finds
 * the job closed and touches nothing. Waking a sleeping A55 costs about a millisecond, so during a pass (crew_hold) they
 * wait with WFE, which stops the core's clock until the counter's cache line changes. Outside a pass they sleep. */
#include "crew.h"
#include "n2e.h"
#include <limits.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <stdlib.h>
#include <sys/syscall.h>
#include <unistd.h>
enum { HANDS = 6, LAST = 10 };
static int held;
static struct { CrewFn fn; void *arg; int total, chunk; } job;
static int gen __attribute__((aligned(64))), asleep, next __attribute__((aligned(64))), inside __attribute__((aligned(64))), is_open;
#define GET(x) __atomic_load_n(&(x), __ATOMIC_SEQ_CST)
#define PUT(x, v) __atomic_store_n(&(x), (v), __ATOMIC_SEQ_CST)
#define ADD(x, v) __atomic_fetch_add(&(x), (v), __ATOMIC_SEQ_CST)

static void work(int helper) {
    for (;;) {
        /* the last pieces go to the fast cores, so nobody waits for a slow one */
        if (helper && job.total - __atomic_load_n(&next, __ATOMIC_RELAXED) <= LAST * job.chunk) return;
        const int from = ADD(next, job.chunk);
        if (from >= job.total) return;
        job.fn(job.arg, from, from + job.chunk < job.total ? from + job.chunk : job.total);
    }
}
static void *hand(void *arg) {
    cpu_set_t set;
    CPU_ZERO(&set); CPU_SET((int)(intptr_t)arg, &set);
    if (sched_setaffinity(0, sizeof set, &set)) n2_die("crew affinity");
    int seen = 0;
    for (;;) {
        while (GET(gen) == seen) {
            if (GET(held)) {
                int now;
                __asm__ volatile("ldaxr %w0, [%1]\n cmp %w0, %w2\n b.ne 1f\n wfe\n 1: clrex" : "=&r"(now) : "r"(&gen), "r"(seen) : "cc", "memory");
                continue;
            }
            ADD(asleep, 1);
            syscall(SYS_futex, &gen, FUTEX_WAIT_PRIVATE, seen, NULL, NULL, 0);
            ADD(asleep, -1);
        }
        seen = GET(gen);
        ADD(inside, 1);
        if (GET(is_open)) work(1);
        ADD(inside, -1);
    }
    return NULL;
}
static int on = -1;
static void rouse(void) {
    ADD(gen, 1);
    if (GET(asleep)) syscall(SYS_futex, &gen, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
}
static void start(void) {
    if (on < 0) {
        on = getenv("N2_CREW") ? atoi(getenv("N2_CREW")) : HANDS;
        for (int i = 0; on && i < (on > HANDS ? HANDS : on); i++) {
            pthread_t t;
            if (pthread_create(&t, NULL, hand, (void *)(intptr_t)i)) n2_die("crew thread");
            pthread_detach(t);
        }
    }
}
void crew_hold(int yes) {
    start();
    if (!on) return;
    PUT(held, yes);
    rouse();
}
void crew(CrewFn fn, void *arg, int total, int chunk) {
    start();
    if (total <= 0) return;
    job.fn = fn; job.arg = arg; job.total = total; job.chunk = chunk;
    PUT(next, 0);
    if (on) {
        PUT(is_open, 1);
        rouse();
    }
#pragma omp parallel
    work(0);
    PUT(is_open, 0);
    while (GET(inside)) __asm__ volatile("yield");
}
