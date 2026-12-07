# Live mode is only built when SDL2 is installed (sdl2-config found)
SDL_FLAGS := $(shell sdl2-config --cflags --libs 2>/dev/null)
ifneq ($(SDL_FLAGS),)
SDL_FLAGS += -DUSE_SDL
endif

all: assignment.cu
	nvcc -O2 assignment.cu -o assignment.exe -lcufft -lcurand $(SDL_FLAGS)

clean:
	rm -f assignment.exe *.pgm