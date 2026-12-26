SWIFT ?= swiftc
SWIFTFLAGS ?= -O -whole-module-optimization
TARGET := pore-metal
SRC := pore_metal.swift

.PHONY: all clean test

all: $(TARGET)

$(TARGET): $(SRC)
	$(SWIFT) $(SWIFTFLAGS) -framework Metal -framework Foundation -o $(TARGET) $(SRC)

test: $(TARGET)
	uv run --with numpy python3 tests/test_metal.py

clean:
	rm -f $(TARGET)
