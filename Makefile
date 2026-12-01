CXX ?= g++
CXXFLAGS := -O3 -std=c++20 -fPIC -shared -Wall -Wextra -Werror -DACCELERATE_NEW_LAPACK
ARCH_FLAGS :=
LDFLAGS :=

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

ifeq ($(UNAME_M),arm64)
  ARCH_FLAGS := -mcpu=native
  ifeq ($(UNAME_S),Darwin)
    LDFLAGS := -framework Accelerate
  endif
else ifeq ($(UNAME_M),aarch64)
  ARCH_FLAGS := -mcpu=native
else
  ARCH_FLAGS := -mavx2 -mfma
endif

TARGET := src/fp64_moe/_libfp64_kernels.so
SRC := csrc/fp64_kernels.cpp

.PHONY: all kernels clean test bench studio

PYTHON ?= python3

all: kernels

kernels: $(TARGET)

$(TARGET): $(SRC)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(ARCH_FLAGS) $< -o $@ $(LDFLAGS)

clean:
	rm -f $(TARGET)

test: kernels
	pytest -v

bench: kernels
	python3 scripts/demo_benchmark.py

studio:
	PYTHONPATH=src "$(PYTHON)" -m fp64_moe.studio_ui
