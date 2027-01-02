ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk
PROJECT := attention
SRCS := $(ATTN_DIR)/test_attention.cpp $(ATTN_DIR)/vortex_attention.cpp
VX_SRCS := $(ATTN_DIR)/kernel.cpp
VX_HDRS := $(ATTN_DIR)/common.h
KERNEL_LIB := vortex2
include ../common.mk
