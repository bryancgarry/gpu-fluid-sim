/*
 * EN605.617 Final Project: GPU Fluid Simulation
 *
 * A 2D grid fluid simulation on a periodic domain. It starts from the
 * turbulent velocity field I built in Module 9 (cuRAND + cuFFT) and
 * carries dye around it. Each step:
 *   Advect:  semi-Lagrangian advection of the dye and velocity
 *   Project: Jacobi pressure solve, warm started from the last step,
 *            then subtract the pressure gradient so the velocity
 *            stays divergence-free
 *
 * Usage: ./assignment.exe [gridSize] [slope] [seed] [frames]
 *                         [iterations] [mode]
 *
 * Modes:
 *   video:  pipe every frame to ffmpeg to make fluid.mp4 and report
 *           the divergence before and after projection
 *   timing: time each stage on the GPU (global and shared-memory
 *           Jacobi) and CPU from the same starting state, then check
 *           both GPU results against the CPU
 *   all:    video and timing (default)
 *   live:   run in an SDL2 window until it's closed or Escape is
 *           pressed. Drag the mouse to stir in dye, 1-9 pick its
 *           color, E toggles the orbiting emitters, Space pauses,
 *           R resets. Only built when SDL2 is installed, frames is
 *           ignored
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <utility>
#include <chrono>
#include <cufft.h>
#include <curand.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/device_ptr.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>
#include <thrust/extrema.h>
#include <thrust/functional.h>

// The Makefile defines USE_SDL only when SDL2 is installed, so the
// project still builds without it, just without the live mode
#ifdef USE_SDL
#define SDL_MAIN_HANDLED
#include <SDL.h>
#endif

// Default parameters
#define DEFAULT_GRID_SIZE 512
#define DEFAULT_SLOPE     (-5.0f / 3.0f) // Kolmogorov spectrum
#define DEFAULT_SEED      42ULL
#define DEFAULT_FRAMES    300
#define DEFAULT_ITERATIONS 40   // pressure solve Jacobi iterations per step
#define DEFAULT_MODE      "all"
#define MIN_GRID_SIZE     32

// Threads per block for custom kernels
#define BLOCK_SIZE        256
#define BLOCK_DIM         16    // 16 x 16 blocks for 2D grid kernels

// Shared-memory Jacobi tile: a block's cells plus a 2 cell halo
#define HALO              2
#define TILE_DIM          (BLOCK_DIM + 2 * HALO)

// u and v are transformed together in one batched cuFFT call
#define VELOCITY_COMPONENTS 2

// Pass/fail tolerance for the max GPU vs CPU dye difference
#define DYE_TOLERANCE     1e-4

// 8-bit gray level output
#define GRAY_MAX          255.0f

// Video output, frames are piped straight into ffmpeg
#define VIDEO_FILE        "fluid.mp4"
#define VIDEO_FPS         30
#define COMMAND_LENGTH    256

// Simulation settings
#define TIME_STEP         1.0f
#define MAX_SPEED         2.0f  // fastest cell moves this many cells per step
#define DYE_BANDS         8     // even, so the stripes wrap cleanly
#define DIVERGENCE_INTERVAL 30  // frames between divergence reports

// Live window
#define LIVE_WINDOW_SIZE  768   // pixels, the grid is scaled to fit
#define LIVE_TITLE        "GPU Fluid Simulation"
#define COLOR_CHANNELS    3     // live dye is red, green and blue fields
#define COLOR_FADE        0.995f // fraction of the dye kept each step

// Live mode emitters, which orbit the center and shoot colored jets
#define NUM_EMITTERS      3
#define EMITTER_RADIUS    0.02f // splat size, fraction of the grid
#define EMITTER_ORBIT     0.3f  // distance from center, fraction of the grid
#define EMITTER_SPIN      0.005f // radians the emitters orbit per step
#define EMITTER_TILT      0.5f  // radians the jets aim off center
#define EMITTER_STRENGTH  0.08f // dye added per step at an emitter's center
#define EMITTER_FORCE     0.05f // velocity added per step at the center

// Mouse emitter, active while the left button is held
#define MOUSE_STRENGTH    0.15f // dye added per step at the cursor
#define MOUSE_FORCE       0.15f  // fraction of the drag speed added per step
#define NUM_COLORS        9     // colors for the 1-9 keys
#define TITLE_LENGTH      128
#define PI                3.14159265f

struct FieldBuffers {
    cufftComplex *d_psiHat; // random stream function spectrum
    cufftComplex *d_velHat; // u and v spectra, back to back
    float *d_vel;           // real u and v fields, back to back
    float *d_velNext;       // advected u and v, swapped with d_vel
    float *d_divergence;    // velocity divergence, pressure solve input
    float *d_pressure;      // pressure at the current Jacobi iteration
    float *d_pressureNext;  // Jacobi output, swapped with d_pressure
    float *d_speed;         // speed, used to normalize the velocity
    float *d_dye;           // dye density at the current step
    float *d_dyeNext;       // advect output, swapped with d_dye
};

// Host copies of the solver fields for the CPU version
struct HostBuffers {
    float *h_vel;           // u and v fields, back to back
    float *h_velNext;       // advected u and v, swapped with h_vel
    float *h_divergence;    // velocity divergence, pressure solve input
    float *h_pressure;      // pressure at the current Jacobi iteration
    float *h_pressureNext;  // Jacobi output, swapped with h_pressure
    float *h_dye;           // dye density at the current step
    float *h_dyeNext;       // advect output, swapped with h_dye
};

// Accumulated time spent in each solver stage over a run
struct StageTimes {
    double advectMs;
    double divergenceMs;
    double pressureMs;
    double gradientMs;
};

// Either Jacobi kernel, so the pressure solve can run with both
typedef void (*JacobiKernel)(const float *, const float *, float *, int);

/* ------------------------------------------------------------------ */
/* Device helpers                                                     */
/* ------------------------------------------------------------------ */

// Integer wavenumbers of a mode in cuFFT's R2C layout. Columns hold
// kx >= 0, rows past the middle hold negative ky.
__host__ __device__ void modeWavenumbers(int idx, int gridSize,
                                         float &kx, float &ky)
{
    int halfWidth = gridSize / 2 + 1;
    int row = idx / halfWidth;
    kx = idx % halfWidth;
    ky = (row <= gridSize / 2) ? row : row - gridSize;
}

/* ------------------------------------------------------------------ */
/* Kernels                                                            */
/* ------------------------------------------------------------------ */

// Shape the Gaussian noise into a turbulence spectrum and build the
// velocity spectra from it. psiHat is a stream function, so
// uHat = i*ky*psiHat and vHat = -i*kx*psiHat, which makes the
// velocity field divergence-free by construction.
__global__ void shapeSpectrum(const cufftComplex *psiHat,
                              cufftComplex *velHat, int gridSize,
                              float slope)
{
    int modeCount = gridSize * (gridSize / 2 + 1);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= modeCount)
        return;

    float kx, ky;
    modeWavenumbers(idx, gridSize, kx, ky);
    float k = sqrtf(kx * kx + ky * ky);

    // E(k) ~ k^slope needs |psiHat| ~ k^((slope - 3) / 2).
    // The mean (k = 0) and Nyquist modes are left at zero.
    float amp = 0.0f;
    if (k > 0.0f && kx < gridSize / 2 && ky != gridSize / 2)
        amp = powf(k, (slope - 3.0f) * 0.5f);

    float a = psiHat[idx].x * amp;
    float b = psiHat[idx].y * amp;

    // Multiplying (a + bi) by i gives (-b + ai)
    velHat[idx]             = make_cuComplex(-ky * b,  ky * a);
    velHat[idx + modeCount] = make_cuComplex( kx * b, -kx * a);
}

// Speed sqrt(u^2 + v^2) at each cell
__global__ void computeSpeed(const float *vel, float *speed,
                             int gridSize)
{
    int cellCount = gridSize * gridSize;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cellCount)
        return;

    float u = vel[idx];
    float v = vel[idx + cellCount];
    speed[idx] = sqrtf(u * u + v * v);
}

// Starting dye pattern: horizontal stripes, so the stretching and
// folding from the turbulence is easy to see
__global__ void initDye(float *dye, int gridSize)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gridSize || y >= gridSize)
        return;

    dye[y * gridSize + x] = (y * DYE_BANDS / gridSize) % 2;
}

/* ------------------------------------------------------------------ */
/* Solver cell updates                                                */
/* ------------------------------------------------------------------ */

// Per-cell versions of each solver step. The GPU kernels and the CPU
// loops both call these, so both sides do the same math

// Periodic neighbor index, offset cells away along one axis
__host__ __device__ int wrap(int i, int offset, int gridSize)
{
    return (i + offset + gridSize) % gridSize;
}

// Bilinear sample of the field at a fractional cell position. The
// domain is periodic, so positions off one edge wrap to the other
__host__ __device__ float sampleWrapped(const float *field, int gridSize,
                                        float x, float y)
{
    float fx = floorf(x);
    float fy = floorf(y);
    float tx = x - fx;
    float ty = y - fy;

    int x0 = ((int)fx % gridSize + gridSize) % gridSize;
    int y0 = ((int)fy % gridSize + gridSize) % gridSize;
    int x1 = wrap(x0, 1, gridSize);
    int y1 = wrap(y0, 1, gridSize);

    const float *row0 = field + y0 * gridSize;
    const float *row1 = field + y1 * gridSize;
    float top    = row0[x0] * (1.0f - tx) + row0[x1] * tx;
    float bottom = row1[x0] * (1.0f - tx) + row1[x1] * tx;
    return top * (1.0f - ty) + bottom * ty;
}

// Advection calculation, the cell traces backward along the velocity
// field and takes the value from where it came from
__host__ __device__ float advectCell(const float *src, const float *vel,
                                     int gridSize, int x, int y)
{
    int cellCount = gridSize * gridSize;
    int idx = y * gridSize + x;
    return sampleWrapped(src, gridSize,
                         x - TIME_STEP * vel[idx],
                         y - TIME_STEP * vel[idx + cellCount]);
}

// Central difference divergence du/dx + dv/dy
__host__ __device__ float divergenceCell(const float *vel, int gridSize,
                                         int x, int y)
{
    const float *v = vel + gridSize * gridSize;
    return 0.5f * (vel[y * gridSize + wrap(x, 1, gridSize)]
                 - vel[y * gridSize + wrap(x, -1, gridSize)]
                 + v[wrap(y, 1, gridSize) * gridSize + x]
                 - v[wrap(y, -1, gridSize) * gridSize + x]);
}

// Jacobi iteration of the pressure equation, laplacian(p) = div. The
// neighbors are 2 cells out to match the central differences used for
// the divergence and gradient, otherwise the divergence stalls
__host__ __device__ float pressureCell(const float *divergence,
                                       const float *guess, int gridSize,
                                       int x, int y)
{
    float neighbors = guess[y * gridSize + wrap(x, -2, gridSize)]
                    + guess[y * gridSize + wrap(x, 2, gridSize)]
                    + guess[wrap(y, -2, gridSize) * gridSize + x]
                    + guess[wrap(y, 2, gridSize) * gridSize + x];

    return 0.25f * neighbors - divergence[y * gridSize + x];
}

// Subtract the pressure gradient from the cell's velocity, which removes
// its divergent part. Only this cell is written, so it can run in place
__host__ __device__ void subtractGradientCell(float *vel,
                                              const float *pressure,
                                              int gridSize, int x, int y)
{
    int cellCount = gridSize * gridSize;
    int idx = y * gridSize + x;

    vel[idx] -= 0.5f * (pressure[y * gridSize + wrap(x, 1, gridSize)]
                      - pressure[y * gridSize + wrap(x, -1, gridSize)]);
    vel[idx + cellCount] -=
        0.5f * (pressure[wrap(y, 1, gridSize) * gridSize + x]
              - pressure[wrap(y, -1, gridSize) * gridSize + x]);
}

/* ------------------------------------------------------------------ */
/* Solver kernels                                                     */
/* ------------------------------------------------------------------ */

__global__ void advect(const float *src, float *dst, const float *vel,
                       int gridSize)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gridSize || y >= gridSize)
        return;

    dst[y * gridSize + x] = advectCell(src, vel, gridSize, x, y);
}

__global__ void computeDivergence(const float *vel, float *divergence,
                                  int gridSize)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gridSize || y >= gridSize)
        return;

    divergence[y * gridSize + x] = divergenceCell(vel, gridSize, x, y);
}

__global__ void pressureJacobi(const float *divergence,
                               const float *guess, float *result,
                               int gridSize)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gridSize || y >= gridSize)
        return;

    result[y * gridSize + x] =
        pressureCell(divergence, guess, gridSize, x, y);
}

// Same update as pressureJacobi, but each block loads its tile plus a
// 2 cell halo into shared memory first. Measured slower than the global
// version, see solvePressure
__global__ void pressureJacobiShared(const float *divergence,
                                     const float *guess, float *result,
                                     int gridSize)
{
    __shared__ float tile[TILE_DIM][TILE_DIM];
    int originX = blockIdx.x * BLOCK_DIM - HALO;
    int originY = blockIdx.y * BLOCK_DIM - HALO;

    // Tile is bigger than the block, so threads stride over it and
    // wrap at the edges
    for (int ty = threadIdx.y; ty < TILE_DIM; ty += BLOCK_DIM)
        for (int tx = threadIdx.x; tx < TILE_DIM; tx += BLOCK_DIM)
            tile[ty][tx] = guess[wrap(originY + ty, 0, gridSize) * gridSize
                                 + wrap(originX + tx, 0, gridSize)];
    __syncthreads();

    int x = blockIdx.x * BLOCK_DIM + threadIdx.x;
    int y = blockIdx.y * BLOCK_DIM + threadIdx.y;
    if (x >= gridSize || y >= gridSize)
        return;

    int tx = threadIdx.x + HALO;
    int ty = threadIdx.y + HALO;
    float neighbors = tile[ty][tx - 2] + tile[ty][tx + 2]
                    + tile[ty - 2][tx] + tile[ty + 2][tx];

    result[y * gridSize + x] =
        0.25f * neighbors - divergence[y * gridSize + x];
}

__global__ void subtractGradient(float *vel, const float *pressure,
                                 int gridSize)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gridSize || y >= gridSize)
        return;

    subtractGradientCell(vel, pressure, gridSize, x, y);
}

/* ------------------------------------------------------------------ */
/* Thrust functors                                                    */
/* ------------------------------------------------------------------ */

struct Square {
    __host__ __device__ float operator()(float x) const
    {
        return x * x;
    }
};

// Map a value in [0, maxValue] to an 8-bit gray level
struct ToGray {
    float maxValue;

    __host__ __device__ unsigned char operator()(float s) const
    {
        return (unsigned char)(GRAY_MAX * s / maxValue);
    }
};

struct Scale {
    float factor;

    __host__ __device__ float operator()(float x) const
    {
        return x * factor;
    }
};

/* ------------------------------------------------------------------ */
/* Library wrappers                                                   */
/* ------------------------------------------------------------------ */

// Fill the stream function spectrum with complex Gaussian noise.
// A cufftComplex is two floats, so cuRAND writes directly into the
// buffer cuFFT will use later
void generateRandomSpectrum(cufftComplex *d_psiHat, int modeCount,
                            unsigned long long seed)
{
    curandGenerator_t gen;
    curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
    curandSetPseudoRandomGeneratorSeed(gen, seed);
    curandGenerateNormal(gen, (float *)d_psiHat, 2 * modeCount,
                         0.0f, 1.0f);
    curandDestroyGenerator(gen);
}

// Batched 2D inverse plan covering both velocity components
cufftHandle makeVelocityPlan(int gridSize)
{
    int dims[2] = {gridSize, gridSize};
    int modeCount = gridSize * (gridSize / 2 + 1);
    int cellCount = gridSize * gridSize;

    cufftHandle plan;
    cufftPlanMany(&plan, 2, dims, NULL, 1, modeCount, NULL, 1, cellCount,
                  CUFFT_C2R, VELOCITY_COMPONENTS);
    return plan;
}

// Inverse transform both velocity spectra to real space in one call.
// C2R overwrites its input, so d_velHat is scratch afterward
void spectrumToVelocity(cufftComplex *d_velHat, float *d_vel,
                        int gridSize)
{
    cufftHandle plan = makeVelocityPlan(gridSize);
    cufftExecC2R(plan, d_velHat, d_vel);
    cufftDestroy(plan);
}

/* ------------------------------------------------------------------ */
/* Helpers                                                            */
/* ------------------------------------------------------------------ */

void allocateBuffers(FieldBuffers &buf, int gridSize)
{
    size_t modeCount = (size_t)gridSize * (gridSize / 2 + 1);
    size_t cellCount = (size_t)gridSize * gridSize;

    cudaMalloc(&buf.d_psiHat, modeCount * sizeof(cufftComplex));
    cudaMalloc(&buf.d_velHat,
               VELOCITY_COMPONENTS * modeCount * sizeof(cufftComplex));
    cudaMalloc(&buf.d_vel, VELOCITY_COMPONENTS * cellCount * sizeof(float));
    cudaMalloc(&buf.d_velNext,
               VELOCITY_COMPONENTS * cellCount * sizeof(float));
    cudaMalloc(&buf.d_speed, cellCount * sizeof(float));
    cudaMalloc(&buf.d_dye, cellCount * sizeof(float));
    cudaMalloc(&buf.d_dyeNext, cellCount * sizeof(float));
    cudaMalloc(&buf.d_divergence, cellCount * sizeof(float));
    cudaMalloc(&buf.d_pressure, cellCount * sizeof(float));
    cudaMalloc(&buf.d_pressureNext, cellCount * sizeof(float));
}

void freeBuffers(FieldBuffers &buf)
{
    cudaFree(buf.d_psiHat);
    cudaFree(buf.d_velHat);
    cudaFree(buf.d_vel);
    cudaFree(buf.d_velNext);
    cudaFree(buf.d_speed);
    cudaFree(buf.d_dye);
    cudaFree(buf.d_dyeNext);
    cudaFree(buf.d_divergence);
    cudaFree(buf.d_pressure);
    cudaFree(buf.d_pressureNext);
}

// cuRAND noise into spectral shaping into inverse cuFFT
void generateField(FieldBuffers &buf, int gridSize, float slope,
                   unsigned long long seed)
{
    int modeCount = gridSize * (gridSize / 2 + 1);
    int blocks = (modeCount + BLOCK_SIZE - 1) / BLOCK_SIZE;

    generateRandomSpectrum(buf.d_psiHat, modeCount, seed);
    shapeSpectrum<<<blocks, BLOCK_SIZE>>>(buf.d_psiHat, buf.d_velHat,
                                          gridSize, slope);
    spectrumToVelocity(buf.d_velHat, buf.d_vel, gridSize);
}

// Thrust finds the field's peak value and converts it to gray levels
// on the GPU before writing the raw pixels out. Zero is black, the
// peak is white
void writeFieldPixels(float *d_field, int gridSize, FILE *out)
{
    int cellCount = gridSize * gridSize;
    thrust::device_ptr<float> field(d_field);
    float maxValue = *thrust::max_element(field, field + cellCount);

    thrust::device_vector<unsigned char> pixels(cellCount);
    thrust::transform(field, field + cellCount, pixels.begin(),
                      ToGray{maxValue});
    thrust::host_vector<unsigned char> h_pixels = pixels;

    fwrite(h_pixels.data(), 1, cellCount, out);
}

// Start ffmpeg reading raw 8-bit gray frames from stdin and
// encoding them to an mp4
FILE *openVideo(int gridSize)
{
    char command[COMMAND_LENGTH];
    snprintf(command, COMMAND_LENGTH,
             "ffmpeg -y -loglevel error -f rawvideo -pix_fmt gray "
             "-s %dx%d -r %d -i - -pix_fmt yuv420p %s",
             gridSize, gridSize, VIDEO_FPS, VIDEO_FILE);
    return popen(command, "w");
}

const char *passFail(bool passed)
{
    return passed ? "PASS" : "FAIL";
}

// cuFFT's output is unnormalized, so the raw velocity scale depends on
// the grid size. Rescale so the fastest cell moves MAX_SPEED cells per
// step at every grid size
void normalizeVelocity(FieldBuffers &buf, int gridSize)
{
    int cellCount = gridSize * gridSize;
    int blocks = (cellCount + BLOCK_SIZE - 1) / BLOCK_SIZE;
    computeSpeed<<<blocks, BLOCK_SIZE>>>(buf.d_vel, buf.d_speed,
                                         gridSize);

    thrust::device_ptr<float> speed(buf.d_speed);
    float maxSpeed = *thrust::max_element(speed, speed + cellCount);

    thrust::device_ptr<float> vel(buf.d_vel);
    thrust::transform(vel, vel + VELOCITY_COMPONENTS * cellCount, vel,
                      Scale{MAX_SPEED / maxSpeed});
}

// u and v both trace back through the old velocity, so the swap
// happens after. Anything else the flow carries has to be advected
// before this
void advectVelocity(FieldBuffers &buf, int gridSize, dim3 grid,
                    dim3 block)
{
    int cellCount = gridSize * gridSize;
    advect<<<grid, block>>>(buf.d_vel, buf.d_velNext, buf.d_vel,
                            gridSize);
    advect<<<grid, block>>>(buf.d_vel + cellCount,
                            buf.d_velNext + cellCount, buf.d_vel,
                            gridSize);
    std::swap(buf.d_vel, buf.d_velNext);
}

void advectGpu(FieldBuffers &buf, int gridSize, dim3 grid, dim3 block)
{
    advect<<<grid, block>>>(buf.d_dye, buf.d_dyeNext, buf.d_vel,
                            gridSize);
    advectVelocity(buf, gridSize, grid, block);
    std::swap(buf.d_dye, buf.d_dyeNext);
}

// Jacobi iterations warm started from the last step's pressure. The
// global kernel is the default since it measured faster (it's already
// near the memory bandwidth limit), timing runs both
void solvePressure(FieldBuffers &buf, int gridSize, int iterations,
                   dim3 grid, dim3 block,
                   JacobiKernel jacobi = pressureJacobi)
{
    for (int i = 0; i < iterations; i++) {
        jacobi<<<grid, block>>>(buf.d_divergence, buf.d_pressure,
                                buf.d_pressureNext, gridSize);
        std::swap(buf.d_pressure, buf.d_pressureNext);
    }
}

// Pressure projection: divergence, pressure solve, then subtract the
// pressure gradient so the velocity is divergence-free again
void project(FieldBuffers &buf, int gridSize, int iterations, dim3 grid,
             dim3 block)
{
    computeDivergence<<<grid, block>>>(buf.d_vel, buf.d_divergence,
                                       gridSize);
    solvePressure(buf, gridSize, iterations, grid, block);
    subtractGradient<<<grid, block>>>(buf.d_vel, buf.d_pressure,
                                      gridSize);
}

// RMS of the same central difference divergence the projection uses
double rmsDivergence(FieldBuffers &buf, int gridSize, dim3 grid,
                     dim3 block)
{
    int cellCount = gridSize * gridSize;
    computeDivergence<<<grid, block>>>(buf.d_vel, buf.d_divergence,
                                       gridSize);
    thrust::device_ptr<float> divergence(buf.d_divergence);
    return sqrt(thrust::transform_reduce(divergence,
                                         divergence + cellCount,
                                         Square(), 0.0,
                                         thrust::plus<double>())
                / cellCount);
}

// Starting state shared by the video run and the timing run: the
// normalized turbulent velocity field and the dye stripes
void initSimulation(FieldBuffers &buf, int gridSize, float slope,
                    unsigned long long seed, dim3 grid, dim3 block)
{
    allocateBuffers(buf, gridSize);
    generateField(buf, gridSize, slope, seed);
    normalizeVelocity(buf, gridSize);
    initDye<<<grid, block>>>(buf.d_dye, gridSize);

    // The pressure solve warm starts from the last step, so the first
    // step needs a zero guess
    cudaMemset(buf.d_pressure, 0,
               (size_t)gridSize * gridSize * sizeof(float));
}

// Each step advect the dye and the velocity, project the velocity back
// to divergence-free, and pipe the dye frame to ffmpeg
void runSimulation(int gridSize, float slope, unsigned long long seed,
                   int frames, int iterations)
{
    FieldBuffers buf;
    dim3 block(BLOCK_DIM, BLOCK_DIM);
    dim3 grid((gridSize + BLOCK_DIM - 1) / BLOCK_DIM,
              (gridSize + BLOCK_DIM - 1) / BLOCK_DIM);
    initSimulation(buf, gridSize, slope, seed, grid, block);

    FILE *video = openVideo(gridSize);
    for (int frame = 0; frame < frames; frame++) {
        writeFieldPixels(buf.d_dye, gridSize, video);
        advectGpu(buf, gridSize, grid, block);

        if (frame % DIVERGENCE_INTERVAL == 0)
            printf("  Frame %4d | RMS divergence before %9.2e",
                   frame, rmsDivergence(buf, gridSize, grid, block));
        project(buf, gridSize, iterations, grid, block);
        if (frame % DIVERGENCE_INTERVAL == 0)
            printf(" | after %9.2e\n",
                   rmsDivergence(buf, gridSize, grid, block));
    }
    pclose(video);
    printf("Wrote %d frames to %s\n\n", frames, VIDEO_FILE);

    freeBuffers(buf);
}

/* ------------------------------------------------------------------ */
/* CPU solver                                                         */
/* ------------------------------------------------------------------ */

void allocateHostBuffers(HostBuffers &host, int gridSize)
{
    size_t bytes = (size_t)gridSize * gridSize * sizeof(float);

    host.h_vel = (float *)malloc(VELOCITY_COMPONENTS * bytes);
    host.h_velNext = (float *)malloc(VELOCITY_COMPONENTS * bytes);
    host.h_divergence = (float *)malloc(bytes);
    host.h_pressure = (float *)malloc(bytes);
    host.h_pressureNext = (float *)malloc(bytes);
    host.h_dye = (float *)malloc(bytes);
    host.h_dyeNext = (float *)malloc(bytes);
}

void freeHostBuffers(HostBuffers &host)
{
    free(host.h_vel);
    free(host.h_velNext);
    free(host.h_divergence);
    free(host.h_pressure);
    free(host.h_pressureNext);
    free(host.h_dye);
    free(host.h_dyeNext);
}

// CPU version of advectGpu
void advectCpu(HostBuffers &host, int gridSize)
{
    int cellCount = gridSize * gridSize;
    for (int y = 0; y < gridSize; y++) {
        for (int x = 0; x < gridSize; x++) {
            int idx = y * gridSize + x;
            host.h_dyeNext[idx] =
                advectCell(host.h_dye, host.h_vel, gridSize, x, y);
            host.h_velNext[idx] =
                advectCell(host.h_vel, host.h_vel, gridSize, x, y);
            host.h_velNext[idx + cellCount] =
                advectCell(host.h_vel + cellCount, host.h_vel,
                           gridSize, x, y);
        }
    }
    std::swap(host.h_dye, host.h_dyeNext);
    std::swap(host.h_vel, host.h_velNext);
}

// CPU versions of the three projection stages
void computeDivergenceCpu(HostBuffers &host, int gridSize)
{
    for (int y = 0; y < gridSize; y++)
        for (int x = 0; x < gridSize; x++)
            host.h_divergence[y * gridSize + x] =
                divergenceCell(host.h_vel, gridSize, x, y);
}

void solvePressureCpu(HostBuffers &host, int gridSize, int iterations)
{
    for (int i = 0; i < iterations; i++) {
        for (int y = 0; y < gridSize; y++)
            for (int x = 0; x < gridSize; x++)
                host.h_pressureNext[y * gridSize + x] =
                    pressureCell(host.h_divergence, host.h_pressure,
                                 gridSize, x, y);
        std::swap(host.h_pressure, host.h_pressureNext);
    }
}

void subtractGradientCpu(HostBuffers &host, int gridSize)
{
    for (int y = 0; y < gridSize; y++)
        for (int x = 0; x < gridSize; x++)
            subtractGradientCell(host.h_vel, host.h_pressure, gridSize,
                                 x, y);
}

/* ------------------------------------------------------------------ */
/* Timing                                                             */
/* ------------------------------------------------------------------ */

// Largest absolute difference between the GPU and CPU dye fields
float maxDifference(const float *d_dye, const float *h_dye, int gridSize)
{
    int cellCount = gridSize * gridSize;
    float *h_gpuDye = (float *)malloc(cellCount * sizeof(float));
    cudaMemcpy(h_gpuDye, d_dye, cellCount * sizeof(float),
               cudaMemcpyDeviceToHost);

    float maxDiff = 0.0f;
    for (int i = 0; i < cellCount; i++)
        maxDiff = fmaxf(maxDiff, fabsf(h_gpuDye[i] - h_dye[i]));

    free(h_gpuDye);
    return maxDiff;
}

double totalMs(const StageTimes &times)
{
    return times.advectMs + times.divergenceMs + times.pressureMs
         + times.gradientMs;
}

double elapsedMs(std::chrono::steady_clock::time_point start,
                 std::chrono::steady_clock::time_point end)
{
    return std::chrono::duration<double, std::milli>(end - start).count();
}

double eventMs(cudaEvent_t start, cudaEvent_t end)
{
    float ms;
    cudaEventElapsedTime(&ms, start, end);
    return ms;
}

// GPU steps with an event between each stage. The stage events are
// read back once per frame, after the last one completes
StageTimes timeGpu(FieldBuffers &buf, int gridSize, int frames,
                   int iterations, dim3 grid, dim3 block,
                   JacobiKernel jacobi)
{
    StageTimes times = {};
    cudaEvent_t events[5];
    for (int i = 0; i < 5; i++)
        cudaEventCreate(&events[i]);

    for (int frame = 0; frame < frames; frame++) {
        cudaEventRecord(events[0]);
        advectGpu(buf, gridSize, grid, block);
        cudaEventRecord(events[1]);
        computeDivergence<<<grid, block>>>(buf.d_vel, buf.d_divergence,
                                           gridSize);
        cudaEventRecord(events[2]);
        solvePressure(buf, gridSize, iterations, grid, block, jacobi);
        cudaEventRecord(events[3]);
        subtractGradient<<<grid, block>>>(buf.d_vel, buf.d_pressure,
                                          gridSize);
        cudaEventRecord(events[4]);
        cudaEventSynchronize(events[4]);

        times.advectMs     += eventMs(events[0], events[1]);
        times.divergenceMs += eventMs(events[1], events[2]);
        times.pressureMs   += eventMs(events[2], events[3]);
        times.gradientMs   += eventMs(events[3], events[4]);
    }

    for (int i = 0; i < 5; i++)
        cudaEventDestroy(events[i]);
    return times;
}

// CPU steps with a clock reading between each stage
StageTimes timeCpu(HostBuffers &host, int gridSize, int frames,
                   int iterations)
{
    StageTimes times = {};
    for (int frame = 0; frame < frames; frame++) {
        auto t0 = std::chrono::steady_clock::now();
        advectCpu(host, gridSize);
        auto t1 = std::chrono::steady_clock::now();
        computeDivergenceCpu(host, gridSize);
        auto t2 = std::chrono::steady_clock::now();
        solvePressureCpu(host, gridSize, iterations);
        auto t3 = std::chrono::steady_clock::now();
        subtractGradientCpu(host, gridSize);
        auto t4 = std::chrono::steady_clock::now();

        times.advectMs     += elapsedMs(t0, t1);
        times.divergenceMs += elapsedMs(t1, t2);
        times.pressureMs   += elapsedMs(t2, t3);
        times.gradientMs   += elapsedMs(t3, t4);
    }
    return times;
}

// One row of the timing table
void printStage(const char *name, double gpuMs, double sharedMs,
                double cpuMs, double gpuTotal, double sharedTotal,
                int frames)
{
    printf("  %-15s %9.3f %9.3f %11.3f %7.2fx %8.1fx %6.1f%% %7.1f%%\n",
           name, gpuMs / frames, sharedMs / frames, cpuMs / frames,
           gpuMs / sharedMs, cpuMs / sharedMs, 100.0 * gpuMs / gpuTotal,
           100.0 * sharedMs / sharedTotal);
}

void reportTiming(const StageTimes &gpu, const StageTimes &shared,
                  const StageTimes &cpu, int gridSize, int frames,
                  int iterations, float gpuDiff, float sharedDiff)
{
    double gpuTotal = totalMs(gpu);
    double sharedTotal = totalMs(shared);

    printf("Timing (ms/frame): grid %d x %d | %d frames | "
           "%d Jacobi iterations\n", gridSize, gridSize, frames, iterations);
    printf("  GPU = global-memory Jacobi, Shared = shared-memory Jacobi, "
           "Speedup = CPU / Shared\n");
    printf("  %-15s %9s %9s %11s %8s %9s %7s %8s\n", "Stage", "GPU",
           "Shared", "CPU", "Gain", "Speedup", "GPU %", "Shared %");
    printStage("Advect", gpu.advectMs, shared.advectMs, cpu.advectMs,
               gpuTotal, sharedTotal, frames);
    printStage("Divergence", gpu.divergenceMs, shared.divergenceMs,
               cpu.divergenceMs, gpuTotal, sharedTotal, frames);
    printStage("Pressure solve", gpu.pressureMs, shared.pressureMs,
               cpu.pressureMs, gpuTotal, sharedTotal, frames);
    printStage("Gradient", gpu.gradientMs, shared.gradientMs,
               cpu.gradientMs, gpuTotal, sharedTotal, frames);
    printStage("Total", gpuTotal, sharedTotal, totalMs(cpu), gpuTotal,
               sharedTotal, frames);
    printf("  Max dye diff vs CPU : GPU %9.2e %s | Shared %9.2e %s\n",
           gpuDiff, passFail(gpuDiff < DYE_TOLERANCE), sharedDiff,
           passFail(sharedDiff < DYE_TOLERANCE));
}

// Second set of GPU buffers with the same starting velocity and dye,
// so both Jacobi kernels time identical runs
void copyStartState(FieldBuffers &dst, const FieldBuffers &src,
                    int gridSize)
{
    size_t bytes = (size_t)gridSize * gridSize * sizeof(float);
    allocateBuffers(dst, gridSize);
    cudaMemcpy(dst.d_vel, src.d_vel, VELOCITY_COMPONENTS * bytes,
               cudaMemcpyDeviceToDevice);
    cudaMemcpy(dst.d_dye, src.d_dye, bytes, cudaMemcpyDeviceToDevice);
    cudaMemset(dst.d_pressure, 0, bytes);
}

// Run both GPU Jacobi kernels and the CPU from the same starting
// state, then check each GPU result's final dye against the CPU
void runTiming(int gridSize, float slope, unsigned long long seed,
               int frames, int iterations)
{
    FieldBuffers buf;
    FieldBuffers sharedBuf;
    HostBuffers host;
    dim3 block(BLOCK_DIM, BLOCK_DIM);
    dim3 grid((gridSize + BLOCK_DIM - 1) / BLOCK_DIM,
              (gridSize + BLOCK_DIM - 1) / BLOCK_DIM);
    initSimulation(buf, gridSize, slope, seed, grid, block);
    copyStartState(sharedBuf, buf, gridSize);

    size_t bytes = (size_t)gridSize * gridSize * sizeof(float);
    allocateHostBuffers(host, gridSize);
    cudaMemcpy(host.h_vel, buf.d_vel, VELOCITY_COMPONENTS * bytes,
               cudaMemcpyDeviceToHost);
    cudaMemcpy(host.h_dye, buf.d_dye, bytes, cudaMemcpyDeviceToHost);
    memset(host.h_pressure, 0, bytes);

    StageTimes gpu = timeGpu(buf, gridSize, frames, iterations, grid,
                             block, pressureJacobi);
    StageTimes shared = timeGpu(sharedBuf, gridSize, frames, iterations,
                                grid, block, pressureJacobiShared);
    StageTimes cpu = timeCpu(host, gridSize, frames, iterations);
    reportTiming(gpu, shared, cpu, gridSize, frames, iterations,
                 maxDifference(buf.d_dye, host.h_dye, gridSize),
                 maxDifference(sharedBuf.d_dye, host.h_dye, gridSize));

    freeHostBuffers(host);
    freeBuffers(buf);
    freeBuffers(sharedBuf);
}

/* ------------------------------------------------------------------ */
/* Live mode                                                          */
/* ------------------------------------------------------------------ */

#ifdef USE_SDL

// An emitter adds a Gaussian splat of colored dye and velocity each step
struct Emitter {
    float x, y;    // center, in grid cells
    float r, g, b; // dye added per step at the center
    float u, v;    // velocity added per step at the center
};

// Dye colors for the 1-9 keys. The orbiting emitters use the first three
const float3 PALETTE[NUM_COLORS] = {
    {1.0f, 0.5f, 0.0f}, {0.0f, 1.0f, 1.0f}, {1.0f, 0.0f, 1.0f},
    {1.0f, 0.1f, 0.1f}, {0.1f, 1.0f, 0.2f}, {0.1f, 0.3f, 1.0f},
    {1.0f, 1.0f, 0.0f}, {0.6f, 0.2f, 1.0f}, {1.0f, 1.0f, 1.0f}
};
const char *COLOR_NAMES[NUM_COLORS] = {
    "orange", "cyan", "magenta", "red", "green", "blue", "yellow",
    "purple", "white"
};

// Keyboard and mouse state, updated once per displayed frame
struct LiveInput {
    bool paused;
    bool reset;          // R was pressed, handled by the main loop
    bool emitters;       // orbiting emitters on, toggled with E
    int colorIndex;      // mouse dye color, picked with the 1-9 keys
    bool mouseDown;      // left button held
    int mouseX, mouseY;  // cursor, in window pixels
    int prevMouseX, prevMouseY;
};

struct LiveBuffers {
    float *d_colors;     // r, g and b dye fields, back to back
    float *d_colorsNext; // advect output, swapped with d_colors
    uchar4 *d_pixels;    // window pixels
    uchar4 *h_pixels;    // pinned host copy for SDL
};

// Add the emitter's Gaussian splat of dye and velocity. Distances wrap,
// so a splat near one edge continues across the other
__global__ void emit(float *colors, float *vel, int gridSize, Emitter e)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gridSize || y >= gridSize)
        return;

    int cellCount = gridSize * gridSize;
    int idx = y * gridSize + x;
    float dx = x - e.x;
    float dy = y - e.y;
    dx -= gridSize * roundf(dx / gridSize);
    dy -= gridSize * roundf(dy / gridSize);
    float radius = EMITTER_RADIUS * gridSize;
    float w = expf(-(dx * dx + dy * dy) / (2.0f * radius * radius));

    colors[idx] += e.r * w;
    colors[idx + cellCount] += e.g * w;
    colors[idx + 2 * cellCount] += e.b * w;
    vel[idx] += e.u * w;
    vel[idx + cellCount] += e.v * w;
}

__device__ unsigned char toByte(float value)
{
    return (unsigned char)(GRAY_MAX * fminf(fmaxf(value, 0.0f), 1.0f));
}

// RGB dye fields to opaque window pixels, saturating at 1
__global__ void colorsToRgba(const float *colors, uchar4 *pixels,
                             int cellCount)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cellCount)
        return;

    pixels[idx] = make_uchar4(toByte(colors[idx]),
                              toByte(colors[idx + cellCount]),
                              toByte(colors[idx + 2 * cellCount]), 255);
}

// Emitter i for this step. The three sit evenly around a slowly
// turning circle, with jets aimed inward and tilted so they swirl past
// each other
Emitter makeEmitter(int i, int frame, int gridSize)
{
    float angle = 2.0f * PI * i / NUM_EMITTERS + EMITTER_SPIN * frame;
    float jet = angle + PI + EMITTER_TILT;
    float center = 0.5f * gridSize;
    float orbit = EMITTER_ORBIT * gridSize;
    float3 color = PALETTE[i];

    return {center + orbit * cosf(angle), center + orbit * sinf(angle),
            EMITTER_STRENGTH * color.x, EMITTER_STRENGTH * color.y,
            EMITTER_STRENGTH * color.z,
            EMITTER_FORCE * cosf(jet), EMITTER_FORCE * sinf(jet)};
}

// The mouse emitter sits under the cursor in the selected color and
// pushes the fluid along the direction the mouse is dragged
Emitter makeMouseEmitter(const LiveInput &input, int gridSize)
{
    float scale = (float)gridSize / LIVE_WINDOW_SIZE; // pixels to cells
    float3 color = PALETTE[input.colorIndex];

    return {input.mouseX * scale, input.mouseY * scale,
            MOUSE_STRENGTH * color.x, MOUSE_STRENGTH * color.y,
            MOUSE_STRENGTH * color.z,
            MOUSE_FORCE * (input.mouseX - input.prevMouseX) * scale,
            MOUSE_FORCE * (input.mouseY - input.prevMouseY) * scale};
}

void allocateLiveBuffers(LiveBuffers &live, int gridSize)
{
    size_t cellCount = (size_t)gridSize * gridSize;
    cudaMalloc(&live.d_colors, COLOR_CHANNELS * cellCount * sizeof(float));
    cudaMalloc(&live.d_colorsNext,
               COLOR_CHANNELS * cellCount * sizeof(float));
    cudaMalloc(&live.d_pixels, cellCount * sizeof(uchar4));
    cudaMallocHost(&live.h_pixels, cellCount * sizeof(uchar4));
}

void freeLiveBuffers(LiveBuffers &live)
{
    cudaFree(live.d_colors);
    cudaFree(live.d_colorsNext);
    cudaFree(live.d_pixels);
    cudaFreeHost(live.h_pixels);
}

// Each color channel is traced back through the current velocity, so
// this runs before advectVelocity swaps in the new one
void advectColors(LiveBuffers &live, const float *d_vel, int gridSize,
                  dim3 grid, dim3 block)
{
    int cellCount = gridSize * gridSize;
    for (int c = 0; c < COLOR_CHANNELS; c++)
        advect<<<grid, block>>>(live.d_colors + c * cellCount,
                                live.d_colorsNext + c * cellCount, d_vel,
                                gridSize);
    std::swap(live.d_colors, live.d_colorsNext);
}

// Fade all the dye a little each step, so old mixed dye clears out and
// the emitters' fresh jets stay vivid
void fadeColors(LiveBuffers &live, int gridSize)
{
    thrust::device_ptr<float> colors(live.d_colors);
    thrust::transform(colors,
                      colors + COLOR_CHANNELS * gridSize * gridSize,
                      colors, Scale{COLOR_FADE});
}

// Convert the dye to pixels on the GPU, copy them to the host, and draw
// them as a texture SDL scales up to the window
void drawFrame(LiveBuffers &live, int gridSize, SDL_Renderer *renderer,
               SDL_Texture *texture)
{
    int cellCount = gridSize * gridSize;
    int blocks = (cellCount + BLOCK_SIZE - 1) / BLOCK_SIZE;
    colorsToRgba<<<blocks, BLOCK_SIZE>>>(live.d_colors, live.d_pixels,
                                         cellCount);
    cudaMemcpy(live.h_pixels, live.d_pixels, cellCount * sizeof(uchar4),
               cudaMemcpyDeviceToHost);

    SDL_UpdateTexture(texture, NULL, live.h_pixels,
                      gridSize * sizeof(uchar4));
    SDL_RenderClear(renderer);
    SDL_RenderCopy(renderer, texture, NULL, NULL);
    SDL_RenderPresent(renderer);
}

void updateTitle(SDL_Window *window, const LiveInput &input)
{
    char title[TITLE_LENGTH];
    snprintf(title, TITLE_LENGTH, "%s | color %d: %s%s%s", LIVE_TITLE,
             input.colorIndex + 1, COLOR_NAMES[input.colorIndex],
             input.emitters ? " | emitters on" : "",
             input.paused ? " | paused" : "");
    SDL_SetWindowTitle(window, title);
}

// Drain the SDL event queue and read the mouse. Returns false once the
// window is closed or Escape is pressed
bool handleEvents(LiveInput &input, SDL_Window *window)
{
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
        if (event.type == SDL_QUIT)
            return false;
        if (event.type != SDL_KEYDOWN || event.key.repeat)
            continue;

        SDL_Keycode key = event.key.keysym.sym;
        if (key == SDLK_ESCAPE)
            return false;
        if (key == SDLK_SPACE)
            input.paused = !input.paused;
        else if (key == SDLK_r)
            input.reset = true;
        else if (key == SDLK_e)
            input.emitters = !input.emitters;
        else if (key >= SDLK_1 && key <= SDLK_9)
            input.colorIndex = key - SDLK_1;
        updateTitle(window, input);
    }

    input.prevMouseX = input.mouseX;
    input.prevMouseY = input.mouseY;
    input.mouseDown = SDL_GetMouseState(&input.mouseX, &input.mouseY)
                    & SDL_BUTTON_LMASK;
    return true;
}

// A new turbulent field from the next seed, with the dye and pressure
// cleared
void resetLive(FieldBuffers &buf, LiveBuffers &live, int gridSize,
               float slope, unsigned long long seed)
{
    size_t bytes = (size_t)gridSize * gridSize * sizeof(float);
    generateField(buf, gridSize, slope, seed);
    normalizeVelocity(buf, gridSize);
    cudaMemset(buf.d_pressure, 0, bytes);
    cudaMemset(live.d_colors, 0, COLOR_CHANNELS * bytes);
}

// One live step: feed in dye and velocity from the orbiting emitters
// (when on) and the mouse, then advect, project and fade
void stepLive(FieldBuffers &buf, LiveBuffers &live, const LiveInput &input,
              int gridSize, int iterations, int step, dim3 grid,
              dim3 block)
{
    if (input.emitters)
        for (int i = 0; i < NUM_EMITTERS; i++)
            emit<<<grid, block>>>(live.d_colors, buf.d_vel, gridSize,
                                  makeEmitter(i, step, gridSize));
    if (input.mouseDown)
        emit<<<grid, block>>>(live.d_colors, buf.d_vel, gridSize,
                              makeMouseEmitter(input, gridSize));

    advectColors(live, buf.d_vel, gridSize, grid, block);
    advectVelocity(buf, gridSize, grid, block);
    project(buf, gridSize, iterations, grid, block);
    fadeColors(live, gridSize);
}

// One solver step per displayed frame, vsync paces the loop
int runLive(int gridSize, float slope, unsigned long long seed,
            int iterations)
{
    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        return EXIT_FAILURE;
    }
    SDL_Window *window = SDL_CreateWindow(LIVE_TITLE,
                                          SDL_WINDOWPOS_CENTERED,
                                          SDL_WINDOWPOS_CENTERED,
                                          LIVE_WINDOW_SIZE,
                                          LIVE_WINDOW_SIZE, 0);
    SDL_Renderer *renderer = SDL_CreateRenderer(window, -1,
                                                SDL_RENDERER_PRESENTVSYNC);
    SDL_Texture *texture = SDL_CreateTexture(renderer,
                                             SDL_PIXELFORMAT_RGBA32,
                                             SDL_TEXTUREACCESS_STREAMING,
                                             gridSize, gridSize);
    if (!texture) {
        fprintf(stderr, "SDL window setup failed: %s\n", SDL_GetError());
        SDL_Quit();
        return EXIT_FAILURE;
    }

    FieldBuffers buf;
    LiveBuffers live;
    dim3 block(BLOCK_DIM, BLOCK_DIM);
    dim3 grid((gridSize + BLOCK_DIM - 1) / BLOCK_DIM,
              (gridSize + BLOCK_DIM - 1) / BLOCK_DIM);
    allocateBuffers(buf, gridSize);
    allocateLiveBuffers(live, gridSize);
    resetLive(buf, live, gridSize, slope, seed);

    LiveInput input = {};
    SDL_GetMouseState(&input.mouseX, &input.mouseY);
    updateTitle(window, input);
    printf("Live controls: drag with the left mouse button to stir in dye, "
           "1-9 pick its color,\n"
           "  E toggles the orbiting emitters, Space pauses, "
           "R resets to a new field, Escape quits\n");

    // The step count only advances while running, so the orbiting
    // emitters pick up where they left off after a pause
    int step = 0;
    while (handleEvents(input, window)) {
        if (input.reset) {
            resetLive(buf, live, gridSize, slope, ++seed);
            input.reset = false;
        }
        if (!input.paused)
            stepLive(buf, live, input, gridSize, iterations, step++, grid,
                     block);
        drawFrame(live, gridSize, renderer, texture);
    }

    freeLiveBuffers(live);
    freeBuffers(buf);
    SDL_DestroyTexture(texture);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();
    return EXIT_SUCCESS;
}

#else

int runLive(int gridSize, float slope, unsigned long long seed,
            int iterations)
{
    fprintf(stderr, "Live mode needs SDL2. Install libsdl2-dev and "
            "rebuild.\n");
    return EXIT_FAILURE;
}

#endif

int main(int argc, char **argv)
{
    int gridSize = (argc > 1) ? atoi(argv[1]) : DEFAULT_GRID_SIZE;
    float slope = (argc > 2) ? atof(argv[2]) : DEFAULT_SLOPE;

    // Read seed from command line (or fall back to default)
    unsigned long long seed =
        (argc > 3) ? strtoull(argv[3], NULL, 10) : DEFAULT_SEED;

    int frames = (argc > 4) ? atoi(argv[4]) : DEFAULT_FRAMES;
    int iterations = (argc > 5) ? atoi(argv[5]) : DEFAULT_ITERATIONS;
    const char *mode = (argc > 6) ? argv[6] : DEFAULT_MODE;

    if (gridSize < MIN_GRID_SIZE || slope >= 0.0f || frames < 1
        || iterations < 1 || (strcmp(mode, "video") != 0
                              && strcmp(mode, "timing") != 0
                              && strcmp(mode, "all") != 0
                              && strcmp(mode, "live") != 0)) {
        fprintf(stderr, "Usage: %s [gridSize (>= %d)] [slope (< 0)] "
                "[seed] [frames (>= 1)] [iterations (>= 1)] "
                "[mode (video | timing | all | live)]\n",
                argv[0], MIN_GRID_SIZE);
        return EXIT_FAILURE;
    }

    if (strcmp(mode, "live") == 0)
        return runLive(gridSize, slope, seed, iterations);

    // "all" runs both, so each check only skips the other single mode
    if (strcmp(mode, "timing") != 0)
        runSimulation(gridSize, slope, seed, frames, iterations);
    if (strcmp(mode, "video") != 0)
        runTiming(gridSize, slope, seed, frames, iterations);
    return 0;
}