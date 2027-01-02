ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk
PROJECT := elementwise
SRCS := $(EW_DIR)/test.cpp $(EW_DIR)/host.cpp
VX_SRCS := $(EW_DIR)/kernel.cpp
VX_HDRS := $(EW_DIR)/common.h
KERNEL_LIB := vortex2
include ../common.mk
