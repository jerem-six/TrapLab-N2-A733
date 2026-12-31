/* SPDX-License-Identifier: Apache-2.0 | Copyright 2026 TrapLab | TrapLab-N2-A733 */
/* Shares a loop between the caller's team (A76) and six helpers on the A55 cores. Used only for passes of several tokens. */
#ifndef CREW_H
#define CREW_H
typedef void (*CrewFn)(void *arg, int from, int to);        /* items [from, to); items must not depend on each other */
/* fn must not contain an OpenMP region: libgomp would then bind the helper to one of the caller's cores. */
void crew(CrewFn fn, void *arg, int total, int chunk);      /* returns when every item is done */
void crew_hold(int yes);                                    /* 1 at the start of a pass, 0 at its end */
#endif
