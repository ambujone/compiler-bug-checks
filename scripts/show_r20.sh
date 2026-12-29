#!/bin/bash
# R20: two threads of a pool that was counted as one thread take the room of a convolution at the
# same time. Exits with 1 if the second gets memory past the room that was allocated. This calls the
# functions of frugl_rt.h and not a whole step: the race itself needs luck. SRC is the clone.
set -euo pipefail
dir=$(mktemp -d)
cat >"$dir/t.c" <<'C'
#define _GNU_SOURCE
#define FRUGL_CONV
#include "frugl_rt.h"
#include <stdio.h>
#include <unistd.h>
static frugl_conv g;
static float *got[2];
static void *work(void *p)
{
    int k = *(int *)p, slot;
    usleep(k * 50000);
    got[k] = frugl_conv_take(&g, &slot);
    usleep(200000);
    frugl_conv_give(&g, slot);
    return NULL;
}
int main(void)
{
    pthread_t t[2];
    int k[2] = {0, 1};
    if (!frugl_conv_rooms(NULL, &g, 1024)) return 2;
    for (int i = 0; i < 2; i++) pthread_create(&t[i], NULL, work, &k[i]);
    for (int i = 0; i < 2; i++) pthread_join(t[i], NULL);
    printf("room of %td floats, the second thread writes from float %td on\n", g.floats, got[1] - g.own);
    return got[1] - g.own >= g.floats;
}
C
cc -std=gnu99 -O2 -w -march=native -I"$SRC/crates/frugl-codegen-c/src" "$dir/t.c" -o "$dir/t" -lm -pthread || exit 3
"$dir/t"
