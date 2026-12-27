SWIFT ?= swiftc
SWIFTFLAGS ?= -O -whole-module-optimization
TARGET := pore-metal
DYLIB := libpore_metal.dylib
CORE_SRCS := MetalShaders.swift H6Shaders.swift SlabSupport.swift PoreMetalEngine.swift H6Engine.swift
CLI_SRCS := $(CORE_SRCS) main.swift
LIB_SRCS := $(CORE_SRCS) PoreMetalCAPI.swift

.PHONY: all clean test

all: $(TARGET) $(DYLIB)

$(TARGET): $(CLI_SRCS)
	$(SWIFT) $(SWIFTFLAGS) -framework Metal -framework Foundation -o $(TARGET) $(CLI_SRCS)

$(DYLIB): $(LIB_SRCS)
	$(SWIFT) $(SWIFTFLAGS) -emit-library -framework Metal -framework Foundation \
		-Xlinker -install_name -Xlinker @rpath/$(DYLIB) \
		-o $(DYLIB) $(LIB_SRCS)

test: $(TARGET) $(DYLIB)
	uv run --with numpy python3 tests/test_metal.py

clean:
	rm -f $(TARGET) $(DYLIB)
