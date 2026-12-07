/*
 * GPU Fluid Simulation: EN605.617 Course Project
 *
 * A 2D incompressible fluid simulation on a periodic grid. The starting
 * velocity is a random turbulent field (built with cuRAND and cuFFT,
 * from the Module 9 assignment), and stripes of dye are carried
 * through it. Each step:
 *
 *   Advect:  semi-Lagrangian advection of the dye and the velocity
 *   Project: Jacobi pressure solve, then subtract the pressure
 *            gradient so the velocity stays divergence-free
 *
 * Every frame is piped to ffmpeg to make fluid.mp4. The same solver
 * then runs on the CPU from the same starting state, to time each
 * stage on both sides and check the GPU result.
 *
 * Usage: ./assignment.exe [gridSize] [slope] [seed] [frames]
 *                         [iterations] [mode]
 *
 * Modes:
 *   video:  write fluid.mp4 and report divergence
 *   timing: GPU vs CPU timing and correctness check
 *   all:    video and timing (default)
 *   live:   run in an SDL2 window until it's closed or Escape is
 *           pressed, with orbiting emitters feeding in orange, cyan
 *           and magenta dye. Only available when built with SDL2
 *           installed; frames is ignored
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
#include <thrust/execution_policy.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/extrema.h>
#include <thrust/copy.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>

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
#define MIN_GRID_SIZE     32    // leaves room for the slope fit range

// Threads per block for custom kernels
#define BLOCK_SIZE        256
#define BLOCK_DIM         16    // 16 x 16 blocks for 2D grid kernels

// u and v are transformed together in one batched cuFFT call
#define VELOCITY_COMPONENTS 2

// Wavenumber range used to fit the measured spectrum slope. Very low
// k has too few modes per ring to average out the randomness.
#define FIT_K_MIN         4
#define FIT_K_MAX(n)      ((n) / 4)

// Pass/fail tolerances for the three checks
#define SLOPE_TOLERANCE      0.1
#define ENERGY_TOLERANCE     1e-3
#define DIVERGENCE_TOLERANCE 1e-4
#define DYE_TOLERANCE        1e-4  // max GPU vs CPU dye difference

// Output image params
#define OUTPUT_FORMAT     "speed_%d_%.2f_%llu.pgm"
#define FILENAME_LENGTH   64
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
#define PI                3.14159265f

struct FieldBuffers {
    cufftComplex *d_psiHat; // random stream function spectrum
    cufftComplex *d_velHat; // u and v spectra, back to back
    float *d_vel;           // real u and v fields, back to back
    float *d_velNext;       // advected u and v, swapped with d_vel
    float *d_divergence;    // velocity divergence, pressure solve input
    float *d_pressure;      // pressure at the current Jacobi iteration
    float *d_pressureNext;  // Jacobi output, swapped with d_pressure
    float *d_speed;         // speed for the output image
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

struct RunResults {
    float measuredSlope;    // fitted log-log slope of E(k)
    double energyRatio;     // frequency / real space energy (Parseval)
    double divergence;      // relative divergence, should be ~0
    float generateMs;       // cuRAND + shaping + inverse cuFFT
    float analyzeMs;        // forward cuFFT + Thrust analysis
};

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

// R2C only stores kx >= 0, so kx > 0 modes also stand in for their
// mirrored -kx partners and count twice in any sum over modes
__host__ __device__ float modeWeight(float kx)
{
    return (kx > 0.0f) ? 2.0f : 1.0f;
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

// Speed sqrt(u^2 + v^2) at each cell. Speed follows the energy
// spectrum, so the large eddies stand out in the output image.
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

// Each solver step is written once as a per-cell function. The GPU
// kernels call them with one thread per cell and the CPU solver calls
// them in plain loops, so both sides do exactly the same math.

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

// Jacobi iteration of the pressure Poisson equation, laplacian(p) = div.
// The laplacian is built from the same central differences used for the
// divergence and the gradient, which reach two cells out. That keeps the
// projection consistent, so the measured divergence keeps dropping as
// iterations are added instead of stalling.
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

// Wavenumber ring a spectral mode falls in (rounded to the nearest k)
struct ModeBin {
    int gridSize;

    __host__ __device__ int operator()(int idx) const
    {
        float kx, ky;
        modeWavenumbers(idx, gridSize, kx, ky);
        return (int)roundf(sqrtf(kx * kx + ky * ky));
    }
};

// Kinetic energy |uHat|^2 + |vHat|^2 of one mode, read straight from
// cuFFT's output buffer
struct ModeEnergy {
    const cufftComplex *velHat;
    int gridSize;

    __host__ __device__ float operator()(int idx) const
    {
        int modeCount = gridSize * (gridSize / 2 + 1);
        cufftComplex u = velHat[idx];
        cufftComplex v = velHat[idx + modeCount];
        float kx, ky;
        modeWavenumbers(idx, gridSize, kx, ky);
        return modeWeight(kx)
             * (u.x * u.x + u.y * u.y + v.x * v.x + v.y * v.y);
    }
};

// |kx*uHat + ky*vHat|^2, the spectral divergence of one mode
struct ModeDivergence {
    const cufftComplex *velHat;
    int gridSize;

    __host__ __device__ float operator()(int idx) const
    {
        int modeCount = gridSize * (gridSize / 2 + 1);
        cufftComplex u = velHat[idx];
        cufftComplex v = velHat[idx + modeCount];
        float kx, ky;
        modeWavenumbers(idx, gridSize, kx, ky);
        float re = kx * u.x + ky * v.x;
        float im = kx * u.y + ky * v.y;
        return modeWeight(kx) * (re * re + im * im);
    }
};

// k^2 times the mode's energy, the scale the divergence is compared to
struct ModeGradient {
    const cufftComplex *velHat;
    int gridSize;

    __host__ __device__ float operator()(int idx) const
    {
        float kx, ky;
        modeWavenumbers(idx, gridSize, kx, ky);
        return (kx * kx + ky * ky) * ModeEnergy{velHat, gridSize}(idx);
    }
};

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

// Batched 2D plan covering both velocity components. The distance
// between u and v depends on which side of the transform is complex
cufftHandle makeVelocityPlan(int gridSize, cufftType type)
{
    int dims[2] = {gridSize, gridSize};
    int modeCount = gridSize * (gridSize / 2 + 1);
    int cellCount = gridSize * gridSize;
    int inDist  = (type == CUFFT_R2C) ? cellCount : modeCount;
    int outDist = (type == CUFFT_R2C) ? modeCount : cellCount;

    cufftHandle plan;
    cufftPlanMany(&plan, 2, dims, NULL, 1, inDist, NULL, 1, outDist,
                  type, VELOCITY_COMPONENTS);
    return plan;
}

// Inverse transform both velocity spectra to real space in one call.
// C2R overwrites its input, so d_velHat is scratch afterward
void spectrumToVelocity(cufftComplex *d_velHat, float *d_vel,
                        int gridSize)
{
    cufftHandle plan = makeVelocityPlan(gridSize, CUFFT_C2R);
    cufftExecC2R(plan, d_velHat, d_vel);
    cufftDestroy(plan);
}

// Forward transform the real velocity field back to spectra so the
// result can be checked
void velocityToSpectrum(float *d_vel, cufftComplex *d_velHat,
                        int gridSize)
{
    cufftHandle plan = makeVelocityPlan(gridSize, CUFFT_R2C);
    cufftExecR2C(plan, d_vel, d_velHat);
    cufftDestroy(plan);
}

// Radially binned energy spectrum E(k), computed by Thrust directly
// on cuFFT's output. Every integer ring from 0 up appears, so
// h_spectrum[k] ends up holding the energy in ring k. Returns the
// total energy over all modes.
double measureSpectrum(const cufftComplex *d_velHat, int gridSize,
                       float *h_spectrum)
{
    int modeCount = gridSize * (gridSize / 2 + 1);
    thrust::counting_iterator<int> first(0);
    thrust::device_vector<int> bins(modeCount);
    thrust::device_vector<float> energy(modeCount);
    thrust::device_vector<float> ringEnergy(gridSize);

    thrust::transform(first, first + modeCount, bins.begin(),
                      ModeBin{gridSize});
    thrust::transform(first, first + modeCount, energy.begin(),
                      ModeEnergy{d_velHat, gridSize});

    // Group modes by ring, then sum each ring's energy
    thrust::sort_by_key(bins.begin(), bins.end(), energy.begin());
    auto ends = thrust::reduce_by_key(bins.begin(), bins.end(),
                                      energy.begin(),
                                      thrust::make_discard_iterator(),
                                      ringEnergy.begin());
    thrust::copy(ringEnergy.begin(), ends.second, h_spectrum);
    return thrust::reduce(ringEnergy.begin(), ends.second, 0.0,
                          thrust::plus<double>());
}

// Sum of u^2 + v^2 over the real space grid
double realEnergy(const float *d_vel, int cellCount)
{
    thrust::device_ptr<const float> vel(d_vel);
    return thrust::transform_reduce(vel,
                                    vel + VELOCITY_COMPONENTS * cellCount,
                                    Square(), 0.0, thrust::plus<double>());
}

// RMS spectral divergence relative to the RMS velocity gradient.
// Exact zero in theory, so anything ~0 will pass
double relativeDivergence(const cufftComplex *d_velHat, int gridSize)
{
    int modeCount = gridSize * (gridSize / 2 + 1);
    thrust::counting_iterator<int> first(0);

    double divergence = thrust::transform_reduce(
        thrust::device, first, first + modeCount,
        ModeDivergence{d_velHat, gridSize}, 0.0, thrust::plus<double>());
    double gradient = thrust::transform_reduce(
        thrust::device, first, first + modeCount,
        ModeGradient{d_velHat, gridSize}, 0.0, thrust::plus<double>());
    return sqrt(divergence / gradient);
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

// Least squares slope of log E(k) against log k over [kMin, kMax]
float fitSlope(const float *spectrum, int kMin, int kMax)
{
    double sumX = 0.0, sumY = 0.0, sumXX = 0.0, sumXY = 0.0;
    int count = kMax - kMin + 1;

    for (int k = kMin; k <= kMax; k++) {
        double x = log((double)k);
        double y = log((double)spectrum[k]);
        sumX += x;
        sumY += y;
        sumXX += x * x;
        sumXY += x * y;
    }
    return (count * sumXY - sumX * sumY) / (count * sumXX - sumX * sumX);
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

// Forward cuFFT, then Thrust runs the three checks on its output
void analyzeField(FieldBuffers &buf, int gridSize, RunResults &results)
{
    int cellCount = gridSize * gridSize;
    float *h_spectrum = (float *)malloc(gridSize * sizeof(float));

    velocityToSpectrum(buf.d_vel, buf.d_velHat, gridSize);
    double spectralEnergy = measureSpectrum(buf.d_velHat, gridSize,
                                            h_spectrum);

    // cuFFT is unnormalized, so Parseval's theorem picks up a
    // factor of cellCount between the two sums
    results.energyRatio = spectralEnergy
                        / (cellCount * realEnergy(buf.d_vel, cellCount));
    results.divergence = relativeDivergence(buf.d_velHat, gridSize);
    results.measuredSlope = fitSlope(h_spectrum, FIT_K_MIN,
                                     FIT_K_MAX(gridSize));
    free(h_spectrum);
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

// Speed kernel, then write the speed field's pixels
void writeSpeedPixels(FieldBuffers &buf, int gridSize, FILE *out)
{
    int cellCount = gridSize * gridSize;
    int blocks = (cellCount + BLOCK_SIZE - 1) / BLOCK_SIZE;
    computeSpeed<<<blocks, BLOCK_SIZE>>>(buf.d_vel, buf.d_speed,
                                         gridSize);
    writeFieldPixels(buf.d_speed, gridSize, out);
}

// Binary PGM image of the speed field
void writeSpeedImage(FieldBuffers &buf, int gridSize,
                     const char *filename)
{
    FILE *file = fopen(filename, "wb");
    fprintf(file, "P5\n%d %d\n255\n", gridSize, gridSize);
    writeSpeedPixels(buf, gridSize, file);
    fclose(file);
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

// Report results
void report(int gridSize, float slope, unsigned long long seed,
            const RunResults &results, const char *filename)
{
    printf("Grid %d x %d | Target slope %.3f | Seed %llu\n",
           gridSize, gridSize, slope, seed);
    printf("  Generate (cuRAND + cuFFT) : %9.3f ms\n", results.generateMs);
    printf("  Analyze  (cuFFT + Thrust) : %9.3f ms\n", results.analyzeMs);
    printf("  Measured slope            : %9.3f   %s\n",
           results.measuredSlope,
           passFail(fabs(results.measuredSlope - slope) < SLOPE_TOLERANCE));
    printf("  Parseval energy ratio     : %9.6f   %s\n",
           results.energyRatio,
           passFail(fabs(results.energyRatio - 1.0) < ENERGY_TOLERANCE));
    printf("  Relative divergence       : %9.2e   %s\n",
           results.divergence,
           passFail(results.divergence < DIVERGENCE_TOLERANCE));
    printf("  Speed image               : %s\n\n", filename);
}

// Warm up, time the generate and analyze stages, then report results
void runPipeline(int gridSize, float slope, unsigned long long seed)
{
    FieldBuffers buf;
    RunResults results;
    allocateBuffers(buf, gridSize);

    // Cut library startup cost before anything is timed
    generateField(buf, gridSize, slope, seed);
    analyzeField(buf, gridSize, results);

    cudaEvent_t start, generated, analyzed;
    cudaEventCreate(&start);
    cudaEventCreate(&generated);
    cudaEventCreate(&analyzed);

    cudaEventRecord(start);
    generateField(buf, gridSize, slope, seed);
    cudaEventRecord(generated);
    analyzeField(buf, gridSize, results);
    cudaEventRecord(analyzed);
    cudaEventSynchronize(analyzed);
    cudaEventElapsedTime(&results.generateMs, start, generated);
    cudaEventElapsedTime(&results.analyzeMs, generated, analyzed);

    char filename[FILENAME_LENGTH];
    snprintf(filename, FILENAME_LENGTH, OUTPUT_FORMAT,
             gridSize, slope, seed);
    writeSpeedImage(buf, gridSize, filename);
    report(gridSize, slope, seed, results, filename);

    cudaEventDestroy(start);
    cudaEventDestroy(generated);
    cudaEventDestroy(analyzed);
    freeBuffers(buf);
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

// u and v are both traced back through the same velocity field, so the
// new velocity is only swapped in afterward. Anything else carried by
// the flow has to be advected before this, while d_vel is still the
// old velocity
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

// Jacobi iterations warm started from the previous step's pressure,
// which changes little between steps. The final pressure ends up in
// d_pressure
void solvePressure(FieldBuffers &buf, int gridSize, int iterations,
                   dim3 grid, dim3 block)
{
    for (int i = 0; i < iterations; i++) {
        pressureJacobi<<<grid, block>>>(buf.d_divergence, buf.d_pressure,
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
                   int iterations, dim3 grid, dim3 block)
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
        solvePressure(buf, gridSize, iterations, grid, block);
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

// One row of the timing table: per-frame times, speedup, and the share
// of each side's total time the stage takes
void printStage(const char *name, double gpuMs, double cpuMs,
                double gpuTotal, double cpuTotal, int frames)
{
    printf("  %-15s %10.3f %12.3f %9.1fx %8.1f%% %8.1f%%\n", name,
           gpuMs / frames, cpuMs / frames, cpuMs / gpuMs,
           100.0 * gpuMs / gpuTotal, 100.0 * cpuMs / cpuTotal);
}

void reportTiming(const StageTimes &gpu, const StageTimes &cpu,
                  int gridSize, int frames, int iterations, float maxDiff)
{
    double gpuTotal = totalMs(gpu);
    double cpuTotal = totalMs(cpu);

    printf("Timing (ms/frame): grid %d x %d | %d frames | "
           "%d Jacobi iterations\n", gridSize, gridSize, frames, iterations);
    printf("  %-15s %10s %12s %10s %9s %9s\n", "Stage",
           "GPU", "CPU", "Speedup", "GPU %", "CPU %");
    printStage("Advect", gpu.advectMs, cpu.advectMs,
               gpuTotal, cpuTotal, frames);
    printStage("Divergence", gpu.divergenceMs, cpu.divergenceMs,
               gpuTotal, cpuTotal, frames);
    printStage("Pressure solve", gpu.pressureMs, cpu.pressureMs,
               gpuTotal, cpuTotal, frames);
    printStage("Gradient", gpu.gradientMs, cpu.gradientMs,
               gpuTotal, cpuTotal, frames);
    printStage("Total", gpuTotal, cpuTotal, gpuTotal, cpuTotal, frames);
    printf("  Max dye diff  : %9.2e   %s\n", maxDiff,
           passFail(maxDiff < DYE_TOLERANCE));
}

// Run the same steps on the GPU and CPU from the same starting state,
// with no output inside the timed loops, then compare the final dye
void runTiming(int gridSize, float slope, unsigned long long seed,
               int frames, int iterations)
{
    FieldBuffers buf;
    HostBuffers host;
    dim3 block(BLOCK_DIM, BLOCK_DIM);
    dim3 grid((gridSize + BLOCK_DIM - 1) / BLOCK_DIM,
              (gridSize + BLOCK_DIM - 1) / BLOCK_DIM);
    initSimulation(buf, gridSize, slope, seed, grid, block);

    size_t bytes = (size_t)gridSize * gridSize * sizeof(float);
    allocateHostBuffers(host, gridSize);
    cudaMemcpy(host.h_vel, buf.d_vel, VELOCITY_COMPONENTS * bytes,
               cudaMemcpyDeviceToHost);
    cudaMemcpy(host.h_dye, buf.d_dye, bytes, cudaMemcpyDeviceToHost);
    memset(host.h_pressure, 0, bytes);

    StageTimes gpu = timeGpu(buf, gridSize, frames, iterations, grid,
                             block);
    StageTimes cpu = timeCpu(host, gridSize, frames, iterations);
    reportTiming(gpu, cpu, gridSize, frames, iterations,
                 maxDifference(buf.d_dye, host.h_dye, gridSize));

    freeHostBuffers(host);
    freeBuffers(buf);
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

// Live dye colors: orange, cyan, magenta
__host__ __device__ float3 paletteColor(int i)
{
    switch (i % 3) {
    case 0:  return make_float3(1.0f, 0.5f, 0.0f);
    case 1:  return make_float3(0.0f, 1.0f, 1.0f);
    default: return make_float3(1.0f, 0.0f, 1.0f);
    }
}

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

// Emitter i's position and jet for this step. The three emitters sit
// evenly around a circle that slowly turns, and each jet aims inward,
// tilted off center so the jets swirl past each other
Emitter makeEmitter(int i, int frame, int gridSize)
{
    float angle = 2.0f * PI * i / NUM_EMITTERS + EMITTER_SPIN * frame;
    float jet = angle + PI + EMITTER_TILT;
    float center = 0.5f * gridSize;
    float orbit = EMITTER_ORBIT * gridSize;
    float3 color = paletteColor(i);

    return {center + orbit * cosf(angle), center + orbit * sinf(angle),
            EMITTER_STRENGTH * color.x, EMITTER_STRENGTH * color.y,
            EMITTER_STRENGTH * color.z,
            EMITTER_FORCE * cosf(jet), EMITTER_FORCE * sinf(jet)};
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

// Drain the SDL event queue. Returns false once the window is closed
// or Escape is pressed
bool handleEvents()
{
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
        if (event.type == SDL_QUIT)
            return false;
        if (event.type == SDL_KEYDOWN
            && event.key.keysym.sym == SDLK_ESCAPE)
            return false;
    }
    return true;
}

// One solver step per displayed frame, with colored dye fed in by the
// orbiting emitters and slowly faded out. Vsync paces the loop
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
    initSimulation(buf, gridSize, slope, seed, grid, block);
    allocateLiveBuffers(live, gridSize);

    // Start with no dye, the emitters fill the window in
    cudaMemset(live.d_colors, 0,
               COLOR_CHANNELS * (size_t)gridSize * gridSize * sizeof(float));

    for (int frame = 0; handleEvents(); frame++) {
        for (int i = 0; i < NUM_EMITTERS; i++)
            emit<<<grid, block>>>(live.d_colors, buf.d_vel, gridSize,
                                  makeEmitter(i, frame, gridSize));
        advectColors(live, buf.d_vel, gridSize, grid, block);
        advectVelocity(buf, gridSize, grid, block);
        project(buf, gridSize, iterations, grid, block);
        fadeColors(live, gridSize);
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