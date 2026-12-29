ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := llama2

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

MODEL_DIR ?= $(HOME)/models

OPTS ?= $(MODEL_DIR)/stories15M.bin -z $(MODEL_DIR)/tokenizer.bin -t 0 -s 42 -n 4

KERNEL_LIB := vortex2

include ../common.mk

CXXFLAGS += -Wno-error
