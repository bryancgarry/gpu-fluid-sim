# GPU Fluid Simulation

A 2D grid fluid simulation in CUDA for my final project for the EN605.617 Intro to GPU Programming course. A turbulent starting field from cuRAND and cuFFT carries dye around, and each step advects the dye and velocity and then runs a Jacobi pressure projection. The same solver also runs on the CPU for timing and correctness checks.

## Requirements

- CUDA toolkit (`nvcc`, cuFFT, cuRAND)
- ffmpeg, for the video output: `sudo apt install ffmpeg`
- SDL2, optional and only needed for live mode: `sudo apt install libsdl2-dev`

## Build

```bash
./assignment/build.sh
```

## Run

```bash
./assignment/run.sh [gridSize] [slope] [seed] [frames] [iterations] [mode]
```

| Argument     | Default | Description                                  |
|--------------|---------|----------------------------------------------|
| `gridSize`   | 512     | Grid width and height, at least 32           |
| `slope`      | -1.6667 | Energy spectrum slope of the starting field  |
| `seed`       | 42      | Random seed for the starting field           |
| `frames`     | 300     | Number of simulation steps                   |
| `iterations` | 40      | Jacobi pressure iterations per step          |
| `mode`       | all     | `video`, `timing`, `all` or `live`           |

Modes:

- `video`: writes `assignment/fluid.mp4` and prints the divergence before and after projection
- `timing`: times each stage on the GPU (global and shared-memory Jacobi) and on the CPU, then checks both GPU results against the CPU
- `all`: runs `video` and then `timing`
- `live`: opens an interactive window (needs SDL2, and ignores `frames`)

Examples:

```bash
./assignment/run.sh                                  # defaults, video + timing
./assignment/run.sh 1024 -1.6667 42 50 40 timing     # timing only at 1024 x 1024
./assignment/run.sh 512 -1.6667 42 300 40 live       # interactive window
```

## Live mode controls

| Input        | Action                          |
|--------------|---------------------------------|
| Left drag    | Stir in dye                     |
| 1-9          | Pick the dye color              |
| E            | Toggle the orbiting emitters    |
| Space        | Pause                           |
| R            | Reset to a new turbulent field  |
| Escape       | Quit                            |
