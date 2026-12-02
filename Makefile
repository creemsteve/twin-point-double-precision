UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

# Prefer clang++ on Darwin so Homebrew GCC does not break -framework Accelerate.
ifeq ($(origin CXX),default)
  ifeq ($(UNAME_S),Darwin)
    CXX := clang++
  else
    CXX := g++
  endif
endif

CXXFLAGS ?= -O3
EXTRA_CXXFLAGS ?=
BASE_CXXFLAGS := -std=c++20 -fPIC -shared -Wall -Wextra -Werror
ARCH_FLAGS ?=
LDFLAGS ?=
FP64_MOE_PORTABLE ?= 0
OPENMP ?= 0

ifeq ($(UNAME_S),Darwin)
  BASE_CXXFLAGS += -DACCELERATE_NEW_LAPACK
  LDFLAGS += -framework Accelerate
endif

ifeq ($(OPENMP),1)
  ifeq ($(UNAME_S),Darwin)
    BASE_CXXFLAGS += -Xpreprocessor -fopenmp
    LDFLAGS += -lomp
  else
    BASE_CXXFLAGS += -fopenmp
    LDFLAGS += -fopenmp
  endif
endif

ifeq ($(strip $(ARCH_FLAGS)),)
  ifneq ($(FP64_MOE_PORTABLE),1)
    ifneq (,$(filter $(UNAME_M),arm64 aarch64))
      ARCH_FLAGS := -mcpu=native
    else ifneq (,$(filter $(UNAME_M),x86_64 amd64))
      ARCH_FLAGS := -mavx2 -mfma
    endif
  endif
endif

TARGET := src/fp64_moe/_libfp64_kernels.so
SRC := csrc/fp64_kernels.cpp

.PHONY: all kernels clean test bench studio

PYTHON ?= python3

all: kernels

kernels: $(TARGET)

$(TARGET): $(SRC)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(BASE_CXXFLAGS) $(EXTRA_CXXFLAGS) $(ARCH_FLAGS) $< -o $@ $(LDFLAGS)

clean:
	rm -f $(TARGET)

test: kernels
	"$(PYTHON)" -m pytest -v

bench: kernels
	"$(PYTHON)" scripts/demo_benchmark.py

studio:
	PYTHONPATH=src "$(PYTHON)" -m fp64_moe.studio_ui
