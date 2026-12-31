/* SPDX-License-Identifier: Apache-2.0 | Copyright 2026 TrapLab | TrapLab-N2-A733 */
/* n2run CHECKPOINT ASSETS --ids 1,2,3 [--ngen N] [--trace DIR] [--logits FILE] [--layers K] [--keep] */
#include "n2e.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <poll.h>
#include <sys/resource.h>

extern int n2_opt_keep_attn, n2_opt_max_visits;
extern void (*n2_opt_visit_done)(int, int, double, double, double, double);

static double peak_mb(void) {
    struct rusage r;
    getrusage(RUSAGE_SELF, &r);
    return r.ru_maxrss / 1024.0;
}

static void visit_done(int v, int l, double load, double attn, double moe, double total) {
    printf("visit %2d layer %2d: load %.2f attn %.2f moe %.2f total %.2f s, peak %.0f MB\n", v, l, load, attn, moe, total, peak_mb());
    fflush(stdout);
}

static void write_f32(const char *path, const float *x, size_t count) {
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(x, sizeof *x, count, f) != count || fclose(f)) n2_die("cannot write %s", path);
}

static void trace_file(void *user, int visit, int layer, const char *tag, const float *x, int n, int dim) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%d_%d_%s.f32", (const char *)user, visit, layer, tag);
    write_f32(path, x, (size_t)n * dim);
}

extern int n2_spec_on;
void n2_keep(N2State *s, int n, int m);

static uint32_t top1(const float *x) {
    uint32_t b = 0;
    for (uint32_t i = 1; i < N2_VOCAB; i++) if (x[i] > x[b]) b = i;
    return b;
}

/* Longest suffix (4..1 tokens) seen earlier in the context; its continuation is the draft. No model weights involved. */
static int draft(const uint32_t *t, int n, int k, uint32_t *out) {
    for (int g = 4; g >= 1; g--)
        for (int i = n - g - 1; i >= 0; i--)
            if (!memcmp(t + i, t + n - g, g * sizeof *t)) {
                int c = 0;
                for (int j = i + g; c < k && j < n; j++) out[c++] = t[j];
                return c;
            }
    return 0;
}

int n2_len(const N2State *s);
float *n2_mark(const N2State *s);
void n2_rewind(N2State *s, const float *mark, int len);

/* Stay running. --ids is the fixed opening, read once. Commands on stdin, one per line:
 *   say MAX ID,ID,...   append the tokens to the conversation and answer with at most MAX tokens
 *   stop                end the answer being written
 *   new                 forget the conversation, keep the opening
 *   quit                (or end of input)
 * The last token of an answer is held back and read with the next "say", so nothing is read twice. */
static void serve(N2State *s, int cap, float *logits) {
    enum { END = 200006, LINE = 1 << 20, PIECE = 256 };
    const int base = n2_len(s);
    float *mark = n2_mark(s);
    char *line = n2_alloc(LINE);
    uint32_t *in = n2_alloc((size_t)(cap + 1) * sizeof *in), held = 0;
    int have = 0;
    setvbuf(stdin, NULL, _IONBF, 0);            /* poll() below must see every waiting line */
    printf("ready %d of %d\n", base, cap);
    fflush(stdout);
    while (fgets(line, LINE, stdin)) {
        line[strcspn(line, "\r\n")] = 0;
        if (!strcmp(line, "quit")) break;
        if (!*line || !strcmp(line, "stop")) continue;
        if (!strcmp(line, "new")) {
            n2_rewind(s, mark, base);
            have = 0;
            printf("ready %d of %d\n", base, cap);
            fflush(stdout);
            continue;
        }
        char *p = line + 4, *end = p;
        const long max = strncmp(line, "say ", 4) ? 0 : strtol(p, &end, 10);
        int n = 0, bad = max < 1 || *end != ' ';
        if (have) in[n++] = held;
        for (p = end + !bad; !bad && *p; p = *end ? end + 1 : end) {
            const unsigned long id = strtoul(p, &end, 10);
            if (end == p || id >= N2_VOCAB || (*end && *end != ',')) bad = 1;
            else if (n >= cap - n2_len(s)) { bad = 2; }
            else in[n++] = (uint32_t)id;
        }
        if (bad || n == have) {                 /* nothing was read, the conversation is unchanged */
            printf("error %s\n", bad == 2 ? "conversation full" : "bad command");
            fflush(stdout);
            continue;
        }
        double t = n2_now();
        for (int at = 0; at < n; at += PIECE)   /* long messages in pieces, so the working buffers stay small */
            n2_forward(s, in + at, n - at < PIECE ? n - at : PIECE, at + PIECE >= n ? logits : NULL, NULL, NULL);
        printf("read %d tokens in %.2f s\n", n, n2_now() - t);
        t = n2_now();
        const char *why = "limit";
        int g = 0;
        for (;;) {
            held = top1(logits);
            have = 1;
            printf("token %d: id %u logit %.4f\n", g++, held, logits[held]);
            fflush(stdout);
            if (held == END) { why = "end"; break; }
            if (g >= max) break;
            if (n2_len(s) >= cap) { why = "full"; break; }
            struct pollfd f = { 0, POLLIN, 0 };
            if (poll(&f, 1, 0) > 0) { why = "stop"; break; }    /* any new line, or a closed input, ends the answer */
            n2_forward(s, &held, 1, logits, NULL, NULL);
        }
        printf("done %s %d tokens in %.2f s, context %d of %d\n", why, g, n2_now() - t, n2_len(s), cap);
        fflush(stdout);
    }
    free(mark); free(line); free(in);
}

int main(int argc, char **argv) {
    const char *ids_arg = NULL, *trace = NULL, *logits_path = NULL;
    int ngen = 0, n = 0, keep_open = 0;
    if (argc < 3) n2_die("usage: n2run CHECKPOINT ASSETS --ids 1,2,3 [--ngen N] [--trace DIR] [--logits FILE] [--layers K] [--keep]");
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--keep")) { n2_opt_keep_attn = 1; continue; }
        if (i + 1 >= argc) n2_die("missing value for %s", argv[i]);
        const char *o = argv[i++];
        if (!strcmp(o, "--ids")) ids_arg = argv[i];
        else if (!strcmp(o, "--ngen")) ngen = atoi(argv[i]);
        else if (!strcmp(o, "--serve")) keep_open = atoi(argv[i]);     /* conversation capacity in tokens */
        else if (!strcmp(o, "--trace")) trace = argv[i];
        else if (!strcmp(o, "--logits")) logits_path = argv[i];
        else if (!strcmp(o, "--layers")) n2_opt_max_visits = atoi(argv[i]);
        else n2_die("unknown option %s", o);
    }
    if (!ids_arg || ngen < 0) n2_die("--ids is required and --ngen must not be negative");
    uint32_t *ids = n2_alloc((strlen(ids_arg) / 2 + 2) * sizeof *ids);
    for (const char *p = ids_arg; *p;) {
        char *end;
        const unsigned long id = strtoul(p, &end, 10);
        if (end == p || id >= N2_VOCAB || (*end && *end != ',')) n2_die("bad token list at: %s", p);
        ids[n++] = (uint32_t)id;
        p = *end ? end + 1 : end;
    }
    if (!n) n2_die("no tokens");

    const int full = n2_opt_max_visits >= N2_VISITS;
    double t = n2_now();
    N2 *m = n2_open(argv[1], argv[2]);
    if (keep_open && (!full || keep_open <= n)) n2_die("--serve needs all layers and more room than the opening");
    N2State *s = n2_state_new(m, keep_open ? keep_open : n + ngen + 16);
    float *logits = n2_alloc(N2_VOCAB * sizeof *logits);
    printf("open and state: %.2f s, peak %.0f MB\n", n2_now() - t, peak_mb());
    n2_opt_visit_done = visit_done;
    t = n2_now();
    n2_forward(s, ids, n, full ? logits : NULL, trace ? trace_file : NULL, (void *)trace);
    printf("prompt: %d tokens in %.2f s\n", n, n2_now() - t);
    if (full && logits_path) write_f32(logits_path, logits, N2_VOCAB);
    n2_opt_visit_done = NULL;
    if (keep_open) serve(s, keep_open, logits);
    else if (getenv("N2_SPEC") && full) {
        /* N2_SPEC=K: n-gram drafts of at most K tokens. N2_PLAN=file: MEASUREMENT ONLY, lines "count id id.." force the drafts. */
        const int K = atoi(getenv("N2_SPEC"));
        FILE *plan = getenv("N2_PLAN") ? fopen(getenv("N2_PLAN"), "r") : NULL;
        uint32_t *hist = n2_alloc((n + ngen + 32) * sizeof *hist), in[9];
        float *all = n2_alloc((size_t)9 * N2_VOCAB * sizeof *all);
        int len = n, g = 0, pass = 0;
        memcpy(hist, ids, n * sizeof *hist);
        uint32_t next = top1(logits);
        printf("token 0: id %u logit %.4f\n", next, logits[next]);
        fflush(stdout);
        hist[len++] = next;
        n2_spec_on = 1;
        const double t0 = n2_now();
        while (g < ngen) {
            int c = 0;
            in[0] = next;
            if (plan) { if (fscanf(plan, "%d", &c) != 1) break; for (int i = 0; i < c && i < 8; i++) if (fscanf(plan, "%u", &in[1 + i]) != 1) break; }
            else c = draft(hist, len, K < 8 ? K : 8, in + 1);
            if (c > ngen - g - 1) c = ngen - g - 1;
            t = n2_now();
            n2_forward(s, in, c + 1, all, NULL, NULL);
            int ok = 0;
            for (;; ok++) {
                const float *lg = all + (size_t)ok * N2_VOCAB;
                next = top1(lg);
                hist[len++] = next;
                printf("token %d: id %u logit %.4f\n", ++g, next, lg[next]);
                if (ok == c || in[ok + 1] != next) break;
            }
            n2_keep(s, c + 1, ok + 1);
            printf("pass %d: input %d drafts %d accepted %d time %.3f s\n", ++pass, c + 1, c, ok, n2_now() - t);
            fflush(stdout);
        }
        printf("spec: %d tokens in %d passes, %.2f s\n", g, pass, n2_now() - t0);
    } else for (int g = 0; full; g++) {
        uint32_t best = 0;
        for (uint32_t i = 1; i < N2_VOCAB; i++) if (logits[i] > logits[best]) best = i;
        printf("token %d: id %u logit %.4f\n", g, best, logits[best]);
        fflush(stdout);
        if (g >= ngen) break;                   /* --ngen N runs N incremental steps after the prompt */
        t = n2_now();
        n2_forward(s, &best, 1, logits, NULL, NULL);
        printf("step %d: %.2f s\n", g + 1, n2_now() - t);
    }
    printf("peak resident memory: %.0f MB\n", peak_mb());
    n2_state_free(s);
    n2_close(m);
    free(logits);
    free(ids);
    return 0;
}
