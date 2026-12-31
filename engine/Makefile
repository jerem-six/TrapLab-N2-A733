# SPDX-License-Identifier: Apache-2.0
# make                on the board (Cortex-A76)
# make cross          from another Linux machine with aarch64-linux-gnu-gcc
# make ACCEL=1        adds the experimental GPU and NPU paths; needs OpenCL and the vendor's VIPLite SDK
BUILD ?= build
CC = gcc
ARCH ?= -mcpu=cortex-a76
CFLAGS = -std=c11 -D_GNU_SOURCE -O3 $(ARCH) -fopenmp -Wall -Wextra
SRC = $(wildcard *.c)
LIBS = -lpthread -lm
ifdef ACCEL
SRC := $(filter-out accel_none.c,$(SRC)) accel/gpu_dec.c accel/npu.c
CFLAGS += -I.
LIBS := -lOpenCL -lNBGlinker -lVIPhal $(LIBS)
endif

n2run: $(BUILD)/n2run
cross:
	$(MAKE) CC=aarch64-linux-gnu-gcc BUILD=$(BUILD)/cross n2run

$(BUILD)/n2run: $(SRC:%.c=$(BUILD)/%.o)
	$(CC) $(CFLAGS) -o $@ $^ $(LIBS)
$(BUILD)/%.o: %.c $(wildcard *.h)
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -c -o $@ $<

clean:
	rm -rf $(BUILD)
.PHONY: n2run cross clean
