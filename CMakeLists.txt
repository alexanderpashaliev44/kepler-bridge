cmake_minimum_required(VERSION 3.22)
project(KeplerBridge VERSION 1.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/O2 /W3 /EHsc /permissive- /D_CRT_SECURE_NO_WARNINGS /bigobj /wd4251 /wd4275)
else()
    add_compile_options(-O3 -Wall -Wextra -fPIC)
endif()

set(KEPLER_BIN_OUT_DIR "${CMAKE_BINARY_DIR}/bin" CACHE PATH "Unified output directory for compiled runtime binaries")

function(kepler_set_output_dirs tgt)
    set_target_properties(${tgt} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${KEPLER_BIN_OUT_DIR}"
        LIBRARY_OUTPUT_DIRECTORY "${KEPLER_BIN_OUT_DIR}"
        ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    )
    foreach(CFG DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        set_target_properties(${tgt} PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY_${CFG} "${KEPLER_BIN_OUT_DIR}"
            LIBRARY_OUTPUT_DIRECTORY_${CFG} "${KEPLER_BIN_OUT_DIR}"
            ARCHIVE_OUTPUT_DIRECTORY_${CFG} "${CMAKE_BINARY_DIR}/lib"
        )
    endforeach()
endfunction()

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

# 2. Shared Library: ZLUDA-Style Drop-In CUDA 12 Driver + cuBLAS Shim + High-level C ABI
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
kepler_set_output_dirs(kepler_shim)

# 2b. Standalone PTX 7.x/8.x -> Kepler (sm_30/32/35/37) CLI Lowerer & Live JIT Verifier
add_executable(kepler-ptx-down
    tools/kepler_ptx_down_cli.cpp
)
target_link_libraries(kepler-ptx-down PRIVATE kepler_core)
kepler_set_output_dirs(kepler-ptx-down)

# 3. Core verification binary
add_executable(test_kepler_core
    tests/test_kepler_core.cpp
)
target_link_libraries(test_kepler_core PRIVATE kepler_core kepler_shim)
kepler_set_output_dirs(test_kepler_core)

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
    kepler_set_output_dirs(kepler_fg)
endif()

add_executable(test_kepler_fg
    tests/test_kepler_fg.cpp
)
target_link_libraries(test_kepler_fg PRIVATE kepler_fg_lib)
kepler_set_output_dirs(test_kepler_fg)

# 4. Dynamic Cross-Platform Python / PyTorch / TensorFlow Discovery (Zero Hardcoded Paths!)
option(BUILD_TORCH_KEPLER "Build PyTorch 2.x PrivateUse1 C++ extension if torch is installed" ON)
option(BUILD_TF_PLUGIN    "Build native TensorFlow 2.x PluggableDevice plugin if tensorflow is installed" ON)

find_package(Python3 COMPONENTS Interpreter Development.Module QUIET)
if(NOT Python3_FOUND)
    find_package(Python3 COMPONENTS Interpreter Development QUIET)
endif()

if(Python3_Interpreter_FOUND AND (Python3_Development.Module_FOUND OR Python3_Development_FOUND))
    message(STATUS "Found Python3: ${Python3_EXECUTABLE} (${Python3_VERSION})")

    # 4a. PyTorch 2.x PrivateUse1 Extension (_kepler_C.pyd on Win / _kepler_C.so on Linux)
    if(BUILD_TORCH_KEPLER)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -c "import os, torch; print(os.path.dirname(torch.__file__))"
            RESULT_VARIABLE _TORCH_RC
            OUTPUT_VARIABLE TORCH_SITE
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -c "import torch; print(int(getattr(torch._C, '_GLIBCXX_USE_CXX11_ABI', True)))"
            RESULT_VARIABLE _ABI_RC
            OUTPUT_VARIABLE TORCH_CXX11_ABI
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(_TORCH_RC EQUAL 0 AND EXISTS "${TORCH_SITE}/include")
            add_library(_kepler_C MODULE
                python/torch_kepler/csrc/torch_kepler_ext.cpp
            )
            set_target_properties(_kepler_C PROPERTIES PREFIX "")
            if(WIN32)
                set_target_properties(_kepler_C PROPERTIES SUFFIX ".pyd")
            else()
                set_target_properties(_kepler_C PROPERTIES SUFFIX ".so")
            endif()
            kepler_set_output_dirs(_kepler_C)

            target_compile_definitions(_kepler_C PRIVATE
                TORCH_EXTENSION_NAME=_kepler_C
                TORCH_API_INCLUDE_EXTENSION_H
                NOMINMAX
            )
            if(UNIX AND _ABI_RC EQUAL 0)
                target_compile_definitions(_kepler_C PRIVATE _GLIBCXX_USE_CXX11_ABI=${TORCH_CXX11_ABI})
            endif()

            target_include_directories(_kepler_C PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/include
                "${TORCH_SITE}/include"
                "${TORCH_SITE}/include/torch/csrc/api/include"
                ${Python3_INCLUDE_DIRS}
            )

            # Optional external pybind11 include fallback if not bundled in torch/include
            execute_process(
                COMMAND "${Python3_EXECUTABLE}" -c "import pybind11; print(pybind11.get_include())"
                RESULT_VARIABLE _PYB_RC
                OUTPUT_VARIABLE PYBIND_INC
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET
            )
            if(_PYB_RC EQUAL 0 AND EXISTS "${PYBIND_INC}")
                target_include_directories(_kepler_C PRIVATE "${PYBIND_INC}")
            endif()

            if(WIN32)
                target_link_libraries(_kepler_C PRIVATE
                    kepler_core
                    "${TORCH_SITE}/lib/c10.lib"
                    "${TORCH_SITE}/lib/torch.lib"
                    "${TORCH_SITE}/lib/torch_cpu.lib"
                    "${TORCH_SITE}/lib/torch_python.lib"
                )
                if(TARGET Python3::Module)
                    target_link_libraries(_kepler_C PRIVATE Python3::Module)
                else()
                    target_link_libraries(_kepler_C PRIVATE ${Python3_LIBRARIES})
                endif()
            else()
                target_link_libraries(_kepler_C PRIVATE
                    kepler_core
                    "${TORCH_SITE}/lib/libc10.so"
                    "${TORCH_SITE}/lib/libtorch.so"
                    "${TORCH_SITE}/lib/libtorch_cpu.so"
                    "${TORCH_SITE}/lib/libtorch_python.so"
                )
                set_target_properties(_kepler_C PROPERTIES
                    BUILD_RPATH "${TORCH_SITE}/lib"
                    INSTALL_RPATH "$ORIGIN;${TORCH_SITE}/lib"
                )
            endif()
            message(STATUS "Enabled PyTorch 2.x PrivateUse1 C++ extension (_kepler_C) from ${TORCH_SITE}")
        else()
            message(STATUS "PyTorch not found in ${Python3_EXECUTABLE} — skipping _kepler_C")
        endif()
    endif()

    # 4b. Native TensorFlow 2.x PluggableDevice Plugin (tf_kepler_plugin.dll / libtf_kepler_plugin.so)
    if(BUILD_TF_PLUGIN)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -c "import os, tensorflow as tf; print(os.path.dirname(tf.__file__))"
            RESULT_VARIABLE _TF_RC
            OUTPUT_VARIABLE TF_SITE
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(_TF_RC EQUAL 0 AND EXISTS "${TF_SITE}/include/tensorflow/c/experimental/stream_executor/stream_executor.h")
            set(TF_PLUGIN_SOURCES src/tf_plugin/tf_kepler_plugin.cpp)
            if(MSVC)
                list(APPEND TF_PLUGIN_SOURCES src/tf_plugin/tf_kepler_plugin.def)
            endif()
            add_library(tf_kepler_plugin SHARED ${TF_PLUGIN_SOURCES})
            kepler_set_output_dirs(tf_kepler_plugin)
            target_compile_definitions(tf_kepler_plugin PRIVATE NOMINMAX)
            target_include_directories(tf_kepler_plugin PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/include
                "${TF_SITE}/include"
            )
            if(WIN32)
                target_link_libraries(tf_kepler_plugin PRIVATE
                    kepler_core
                    "${TF_SITE}/python/_pywrap_tensorflow_common.dll.if.lib"
                )
            else()
                if(EXISTS "${TF_SITE}/libtensorflow_framework.so.2")
                    target_link_libraries(tf_kepler_plugin PRIVATE kepler_core "${TF_SITE}/libtensorflow_framework.so.2")
                    set_target_properties(tf_kepler_plugin PROPERTIES
                        BUILD_RPATH "${TF_SITE}"
                        INSTALL_RPATH "$ORIGIN;${TF_SITE}"
                    )
                else()
                    target_link_libraries(tf_kepler_plugin PRIVATE kepler_core)
                    target_link_options(tf_kepler_plugin PRIVATE "-Wl,--unresolved-symbols=ignore-in-object-files")
                endif()
            endif()
            message(STATUS "Enabled Native TensorFlow 2.x PluggableDevice plugin from ${TF_SITE}")
        else()
            message(STATUS "TensorFlow headers not found in ${Python3_EXECUTABLE} — skipping tf_kepler_plugin")
        endif()
    endif()
else()
    message(STATUS "Python3 development headers not found — building C++ core/shim/CLI targets only")
endif()

enable_testing()
add_test(NAME KeplerCoreLiveSilicon COMMAND test_kepler_core)
add_test(NAME KeplerFgDie1Live COMMAND test_kepler_fg)
