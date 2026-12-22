<p align="center">
  <img src="assets/CaeloSPH.svg" width="140" alt="CaeloSPH Logo" />
</p>

<h1 align="center">CaeloSPH</h1>

<p align="center">
  <strong>Open-Source Astrophysical SPH &amp; N-Body Simulation Engine in C++20 &amp; Vulkan 1.3</strong><br/>
  Powered by Caelovista Vulkan Architecture | Licensed under <strong>GNU GPLv3</strong>
</p>

---

## Overview

**CaeloSPH** is an open-source, GPU-accelerated astrophysical Smoothed Particle Hydrodynamics (SPH) and self-gravitating N-Body simulation and visualization tool built with **C++20**, **Vulkan 1.3**, **SDL3**, and **Dear ImGui**.

* **Zero FP64 GPU Requirement**: CPU scientific setup runs in SI double precision, while all GPU compute and rendering pipelines run cleanly on standard FP32 / DS-FP32 hardware.
* **Zero-Copy Compute-to-Render Pipeline**: Particle SoA buffers (`pos_mass`, `vel_h`, `thermo`, `mat_flags`) live in device-local Vulkan SSBOs shared directly between solvers and renderers.
* **Embedded SPIR-V & Self-Contained Assets**: GLSL 460 shaders compiled with `glslc --target-env=vulkan1.3` and embedded at build time.

## Building (Windows x64 / Visual Studio 2022)

Prerequisites:
* Visual Studio 2022 (C++20 / MSVC x64)
* CMake 3.25+
* Python 3.10+ (with Pillow for build-time logo embedding)
* Vulkan SDK (`glslc`)

```powershell
cmake --preset windows-msvc
cmake --build --preset release
ctest --preset release
.\build\windows-msvc\Release\CaeloSPH.exe
```

## Building (Linux / GCC or Clang)

Use a C++20 compiler, CMake 3.25+, Ninja, Python 3.10+ with Pillow, and
`glslc` with Vulkan 1.3 target support. A Vulkan 1.3-capable GPU and an
appropriate Vulkan driver are needed to run the desktop application.

For Ubuntu 24.04 (X11 and Wayland development dependencies):

```sh
sudo apt install build-essential cmake ninja-build python3 python3-pil glslc \
    libvulkan1 libvulkan-dev libx11-dev libxext-dev libxrandr-dev \
    libxcursor-dev libxi-dev libxfixes-dev libxss-dev libxtst-dev \
    libxrender-dev libwayland-dev wayland-protocols \
    libxkbcommon-dev libdrm-dev libgbm-dev libudev-dev libegl-dev
cmake --preset linux-release
cmake --build --preset linux-release
ctest --preset linux-release
./build/linux-release/CaeloSPH
```

For CMake 4, older fetched dependencies may require adding
`-DCMAKE_POLICY_VERSION_MINIMUM=3.5` to the configure command.

For the CPU numerical tests alone (no Vulkan, shaders, SDL, or GUI dependencies):

```sh
cmake --preset linux-core-tests
cmake --build --preset linux-core-tests
ctest --preset linux-core-tests
```

Linux reports fatal C++ errors to stderr as well as an error log. The Windows
native exception dialog remains unchanged.

Useful CLI flags:
* `--validation` — Enable `VK_LAYER_KHRONOS_validation`
* `--no-vsync` — Use `VK_PRESENT_MODE_IMMEDIATE_KHR`
* `--particles-k <N>` — Initial particle count in thousands (10–500)
* `--frames <N>` — Render `N` frames and exit (for automated smoke testing)

## Roadmap

* **Phase 0 (Done)**: CMake + SHA-256 dependency system, CaeloSPH logo & GPLv3, `GpuAllocator`, `descriptor_pools`, Vulkan 1.3 dynamic-rendering context, double-precision anchor camera, ImGui HUD, and SoA SSBO particle preview.
* **Phase 1**: GPU Morton Code + Radix Sort + LBVH + Barnes-Hut self-gravity + variable smoothing length SPH + KDK symplectic integrator + numerical CTest suite.
* **Phase 2**: Tillotson EOS (planetary giant impacts), IISPH, rigid-body coupling, LBVH raymarching isosurface/volume rendering, 16-bit PNG & OpenVDB/HDF5 export, ImPlot science graphs.
* **Phase 3**: Lua (`sol2`) scripting & node editor, relativistic black hole lensing, volumetric atmospheres, elastic-plastic fragmentation, and stellar evolution.

## License

CaeloSPH is free software licensed under the **GNU General Public License v3.0 (GPLv3)**. See [LICENSE](LICENSE) for details.
