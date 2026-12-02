
.RECIPEPREFIX := >

NVCC = nvcc
TARGET = image_processor
SOURCE = src/main.cu
ARCH = sm_75

FLAGS = -O2 -std=c++17 -arch=$(ARCH)

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(SOURCE)
>$(NVCC) $(FLAGS) $(SOURCE) -o $(TARGET)

run: all
>./$(TARGET) --input dataset --output output --operation all --count 500

clean:
>rm -f $(TARGET) test_gpu
