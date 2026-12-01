CXX ?= g++
CXXFLAGS := -O3 -std=c++20 -fPIC -shared -Wall -Wextra -Werror
ARCH_FLAGS := -mavx2 -mfma

TARGET := src/fp64_moe/_libfp64_kernels.so
SRC := csrc/fp64_kernels.cpp

.PHONY: all kernels clean test bench

all: kernels

kernels: $(TARGET)

$(TARGET): $(SRC)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(ARCH_FLAGS) $< -o $@

clean:
	rm -f $(TARGET)

test: kernels
	pytest -v

bench: kernels
	python3 scripts/demo_benchmark.py
