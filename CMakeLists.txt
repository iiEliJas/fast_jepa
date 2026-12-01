cmake_minimum_required(VERSION 3.21 FATAL_ERROR)

project(fastJEPA
  VERSION 0.1.0
  LANGUAGES C
  DESCRIPTION "Fast JEPA in C and CUDA"
)

option(USE_CUDA "Enable CUDA backend" OFF)

if(USE_CUDA)
  if(NOT CUDAToolkit_ROOT AND EXISTS "/usr/local/cuda/bin/nvcc")
    set(CUDAToolkit_ROOT "/usr/local/cuda" CACHE PATH "CUDA toolkit install prefix")
  endif()
  if(NOT CMAKE_CUDA_COMPILER AND DEFINED CUDAToolkit_ROOT)
    set(CMAKE_CUDA_COMPILER "${CUDAToolkit_ROOT}/bin/nvcc")
  endif()
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "75;89" CACHE STRING "CUDA architectures")
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  add_compile_definitions(FJ_WITH_CUDA)
endif()

if(NOT WIN32)
  add_compile_definitions(_POSIX_C_SOURCE=200809L)
endif()

add_compile_options(-Wall -Wextra)

include_directories(csrc tests)

# ---------------------------------------------------------------------------
# wok core (git submodule at external/wok)
# ---------------------------------------------------------------------------
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/external/wok/CMakeLists.txt")
  message(FATAL_ERROR
    "external/wok is missing or empty. Initialize submodules first:\n"
    "  git submodule update --init --recursive")
endif()

# wok is a subdirectory: it only builds the library, and USE_CUDA selects its
# backend.  The FORCE keeps a stale wok backend out of the cache when the
# option is toggled.
set(WOK_WITH_CUDA ${USE_CUDA} CACHE BOOL "" FORCE)
add_subdirectory(external/wok)

include(CTest)
if(BUILD_TESTING)
  add_executable(wok_smoke csrc/smoke/wok_smoke.c)
  target_link_libraries(wok_smoke PRIVATE wok::wok)
  add_test(NAME wok_smoke COMMAND wok_smoke)
endif()

# Placeholder: add sources as implemented.
# add_executable(fastjepa csrc/main.c)
# target_link_libraries(fastjepa m)
