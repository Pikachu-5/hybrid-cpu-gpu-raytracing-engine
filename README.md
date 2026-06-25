# Interactive CPU+GPU Hybrid Real-Time Ray Tracer

A high-performance, interactive real-time hybrid C++ ray tracing engine. Based on the fundamental mathematical principles of ray tracing, this engine features a highly-optimized vectorized execution path, a double-buffered rendering pipeline, and a real-time GPU-accelerated neural network upscaling pipeline.

---

```mermaid
graph TD
    A[Win32 Event Loop] --> B[Camera + World State]
    B --> C{Camera Motion?}
    C -->|Moving| D[Tile Queue: 360p]
    C -->|Static| E[Temporal Accumulation]
    D --> F1[P-core Workers]
    D --> F2[E-core Workers]
    F1 --> G[360p Framebuffer]
    F2 --> G
    E --> G
    G --> H[Fast Bilateral Filter]
    H --> I[OpenVINO Input Tensor A/B]
    I --> J[GPU Upscale: ESPCN 3x]
    J --> K[1080p Output Buffer]
    K --> L[Present to Window]
    T[Telemetry Thread] --> U[Metrics Output]
```

---

## 📊 PC Feasibility & Performance
The engine is built around a highly optimized, double-buffered pipeline designed to achieve smooth, real-time frame rates (30+ FPS at 1080p output):
* **Integrated/Discrete GPU (OpenVINO)**: Model inference takes only **~11 ms**! This leaves a generous ~22 ms frame budget for the CPU to render the 360p frame, easily exceeding the **30 FPS minimum target** with zero-copy overhead and no OpenGL/Vulkan APIs required.
* **CPU Core Execution**: Leverages thread pool task-stealing across performance and efficiency cores to render the primary 360p frame.

---

## ⚡ Architectural Highlights
1. **Vectorized AVX2 SIMD Core (`sphere_avx2.h`)**: Compiles all scene spheres into a contiguous Structure-of-Arrays (SoA) layout (`geometry_soa.h`) and intersects **8 spheres simultaneously** using `__m256` vector float registers, maximizing core utilization.
2. **Dual-Mode Denoiser (`denoiser.h`)**: 
   * **Bilateral Filter (Camera in Motion)**: A highly optimized $3 \times 3$ edge-preserving spatial bilateral filter applied directly on the CPU to clean up noise dynamically.
   * **Temporal Accumulator (Camera Static)**: Progressively accumulates frames when the camera is stationary to converge to a reference-quality path-traced viewport.
3. **Color-Preserving YCbCr Hybrid Upscaler (`openvino_upscaler.h`)**: Converts input RGB to YCbCr space to upscale the high-frequency $Y$ (luminance) channel via GPU-accelerated OpenVINO neural networks, upscales chrominance ($Cb, Cr$) channels via CPU bilinear interpolation in parallel, and merges them back in a single pass. Features an interactive keyboard toggle (**'U'**) to switch between **Smooth High-Definition mode** (Bilinear 3x, perfectly smooth, zero blockiness/checkered artifacts) and **Neural Network mode** (GPU-accelerated ESPCN 3x).
4. **Double-Buffered Pipeline (`main_interactive.cc`)**: Overlaps CPU and GPU workloads. While the CPU thread pool ([thread_pool.h](src/RealTime/thread_pool.h)) renders Frame $N+1$, the GPU upscales Frame $N$ in parallel.
5. **Background Telemetry Thread (`telemetry.h`)**: Pinned to a low-priority thread to output a stable real-time console dashboard (reporting CPU render times, GPU upscale times, FPS, and ray-throughput in MRays/s).

---

## Directory Structure
The repository is organized as follows:

  - `src/` -- Contains the C++ source files.
    - `src/RealTime/` -- Source code for the interactive hybrid GPU upscaled real-time ray tracer.
    - `src/InOneWeekend/` -- Source code for book 1 offline renderer.
    - `src/TheNextWeek/` -- Source code for book 2 offline renderer.
    - `src/TheRestOfYourLife/` -- Source code for book 3 offline renderer.
  - `images/` -- Contains reference images and textures (e.g., `earthmap.jpg`).
  - `tools/` -- Utility tools (like OpenVINO smoke tests).
  - `espcn_3x.onnx` -- High-performance super-resolution model used by OpenVINO.

---

## Building and Running

### Prerequisites
* **CMake** (v3.10 or higher)
* **MSVC** (Visual Studio 2022 recommended) with AVX2 support
* **OpenVINO Runtime** (installed via Python environment or OpenVINO developer SDK)

### Configuration and Build
This project uses CMake. To generate build files, run CMake pointing to your OpenVINO installation path:

```shell
cmake -B build-msvc -S . -DOpenVINO_DIR="<path_to_openvino_cmake_dir>"
```
> **Tip**: If you installed OpenVINO via pip in a virtual environment, your directory will look similar to:
> `C:\Users\<YourUsername>\AppData\Local\Programs\Python\Python312\Lib\site-packages\openvino\cmake` or `.venv\Lib\site-packages\openvino\cmake`

To build the real-time target:
```shell
cmake --build build-msvc --config Release --target realTimeRayTracer
```

### Running the App
All runtime OpenVINO and TBB DLL dependencies are copied automatically to the target directory. Launch the executable from the root directory:
```shell
.\build-msvc\Release\realTimeRayTracer.exe
```

---

## 🎮 Viewport Controls
* **Mouse Left-Click**: Capture mouse pointer and lock cursor to enter mouse-look mode.
* **ESC Key**: Release mouse pointer and exit mouse-look mode.
* **W, A, S, D**: Move camera forward, left, backward, right.
* **Q, E**: Move camera vertically down, up.
* **U Key**: Toggle between **Smooth High-Definition mode** (Bilinear 3x, perfectly smooth, zero blockiness/checkered artifacts) and **Neural Network mode** (GPU-accelerated ESPCN 3x).

---

## License
This project is licensed under the CC0 1.0 Universal License. See `COPYING.txt` for details.
