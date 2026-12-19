cmake_minimum_required(VERSION 3.22)
project(KeplerBridge VERSION 1.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/O2 /W3 /EHsc /permissive- /D_CRT_SECURE_NO_WARNINGS /bigobj)
else()
    add_compile_options(-O3 -Wall -Wextra -fPIC)
endif()

# 1. Core static library: Universal Kepler (sm_30/32/35/37) HAL + SMX BLAS + PTX 8.x Lowerer + LZ4 Fatbin Parser
add_library(kepler_core STATIC
    src/hal/nvapi_telemetry.cpp
    src/hal/cuda_sm30_hal.cpp
    src/kernels/kepler_blas.cpp
    src/ptx_down/ptx_down.cpp
)
target_include_directories(kepler_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels
)
if(UNIX)
    target_link_libraries(kepler_core PUBLIC dl pthread)
endif()

# 2. Shared DLL: ZLUDA-Style Drop-In CUDA 12 Driver + cuBLAS Shim + High-level C ABI
set(KEPLER_SHIM_SOURCES
    src/cuda_shim/kepler_nvcuda.cpp
    src/cuda_shim/kepler_cublas.cpp
)
if(MSVC)
    list(APPEND KEPLER_SHIM_SOURCES src/cuda_shim/kepler_shim.def)
endif()
add_library(kepler_shim SHARED ${KEPLER_SHIM_SOURCES})
target_link_libraries(kepler_shim PRIVATE kepler_core)
target_include_directories(kepler_shim PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# 2b. Standalone PTX 7.x/8.x -> Kepler (sm_30/32/35/37) CLI Lowerer & Live JIT Verifier
add_executable(kepler-ptx-down
    tools/kepler_ptx_down_cli.cpp
)
target_link_libraries(kepler-ptx-down PRIVATE kepler_core)

# 3. Core verification & live-silicon benchmark binary
add_executable(test_kepler_core
    tests/test_kepler_core.cpp
)
target_link_libraries(test_kepler_core PRIVATE kepler_core kepler_shim)

# 3b. KeplerFG: Dual-Die PTX 5.0 Optical-Flow Frame Generator & Live DXGI Overlay
add_library(kepler_fg_lib STATIC
    src/framegen/optical_flow_engine.cpp
)
target_include_directories(kepler_fg_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(kepler_fg_lib PUBLIC kepler_core)

if(WIN32)
    add_executable(kepler_fg
        src/framegen/kepler_fg_app.cpp
    )
    target_link_libraries(kepler_fg PRIVATE kepler_fg_lib d3d11 dxgi dwmapi)
endif()

add_executable(test_kepler_fg
    tests/test_kepler_fg.cpp
)
target_link_libraries(test_kepler_fg PRIVATE kepler_fg_lib)

# 4. PyTorch 2.x PrivateUse1 C++ Extension (_kepler_C.pyd)
option(BUILD_TORCH_KEPLER "Build PyTorch 2.x PrivateUse1 C++ extension" ON)
option(BUILD_TF_PLUGIN    "Build native TensorFlow 2.x PluggableDevice C++ DLL" ON)
set(KEPLER_VENV_DIR "D:/KeplerBridge_Env/venv" CACHE PATH "Python 3.12 venv containing PyTorch 2.x & TensorFlow 2.x")
set(KEPLER_PY_BASE  "C:/Users/PC/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none" CACHE PATH "CPython 3.12 base dir")

if(BUILD_TORCH_KEPLER AND EXISTS "${KEPLER_VENV_DIR}/Lib/site-packages/torch/include")
    set(TORCH_SITE "${KEPLER_VENV_DIR}/Lib/site-packages/torch")
    set(PYBIND_INC "${KEPLER_VENV_DIR}/Lib/site-packages/pybind11/include")

    add_library(_kepler_C MODULE
        python/torch_kepler/csrc/torch_kepler_ext.cpp
    )
    set_target_properties(_kepler_C PROPERTIES
        PREFIX ""
        SUFFIX ".pyd"
    )
    target_compile_definitions(_kepler_C PRIVATE
        TORCH_EXTENSION_NAME=_kepler_C
        TORCH_API_INCLUDE_EXTENSION_H
        NOMINMAX
    )
    target_include_directories(_kepler_C PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${TORCH_SITE}/include
        ${TORCH_SITE}/include/torch/csrc/api/include
        ${PYBIND_INC}
        ${KEPLER_PY_BASE}/Include
    )
    target_link_libraries(_kepler_C PRIVATE
        kepler_core
        "${TORCH_SITE}/lib/c10.lib"
        "${TORCH_SITE}/lib/torch.lib"
        "${TORCH_SITE}/lib/torch_cpu.lib"
        "${TORCH_SITE}/lib/torch_python.lib"
        "${KEPLER_PY_BASE}/libs/python312.lib"
    )
    message(STATUS "Enabled PyTorch 2.x PrivateUse1 C++ extension (_kepler_C.pyd)")
endif()

# 5. Native TensorFlow 2.x PluggableDevice C++ Plugin (tf_kepler_plugin.dll)
#    Implements official StreamExecutor C API (SE_InitPlugin) + C Kernel API (TF_InitKernel)!
if(BUILD_TF_PLUGIN AND EXISTS "${KEPLER_VENV_DIR}/Lib/site-packages/tensorflow/include/tensorflow/c/experimental/stream_executor/stream_executor.h")
    set(TF_SITE "${KEPLER_VENV_DIR}/Lib/site-packages/tensorflow")
    set(TF_PLUGIN_SOURCES src/tf_plugin/tf_kepler_plugin.cpp)
    if(MSVC)
        list(APPEND TF_PLUGIN_SOURCES src/tf_plugin/tf_kepler_plugin.def)
    endif()
    add_library(tf_kepler_plugin SHARED ${TF_PLUGIN_SOURCES})
    target_compile_definitions(tf_kepler_plugin PRIVATE NOMINMAX)
    target_include_directories(tf_kepler_plugin PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${TF_SITE}/include
    )
    target_link_libraries(tf_kepler_plugin PRIVATE
        kepler_core
        "${TF_SITE}/python/_pywrap_tensorflow_common.dll.if.lib"
    )
    message(STATUS "Enabled Native TensorFlow 2.x PluggableDevice C++ plugin (tf_kepler_plugin.dll)")
endif()

enable_testing()
add_test(NAME KeplerCoreLiveSilicon COMMAND test_kepler_core)
add_test(NAME KeplerFgDie1Live COMMAND test_kepler_fg)
