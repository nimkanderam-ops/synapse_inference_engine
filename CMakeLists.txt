cmake_minimum_required(VERSION 3.16)
project(SynapseEngine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Python3 COMPONENTS Interpreter REQUIRED)

set(SYNAPSE_BASE_FLAGS
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-O3 -Wall -Wextra -Wpedantic>
    $<$<CXX_COMPILER_ID:MSVC>:/O2 /W4>
)

set(SYNAPSE_CORE_SOURCES
    src/bench/harness.cpp
    src/core/arch_registry.cpp
    src/core/arena.cpp
    src/core/gguf.cpp
    src/core/logger.cpp
    src/core/model_manager.cpp
    src/core/ops_scalar.cpp
    src/core/state_cache.cpp
    src/core/tensor.cpp
    src/compute/kernels_scalar.cpp
)

set(SYNAPSE_SIMD_SOURCES)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    list(APPEND SYNAPSE_SIMD_SOURCES
        src/compute/kernels_avx2.cpp
        src/compute/kernels_avx512.cpp
    )

    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
        set_source_files_properties(src/compute/kernels_avx2.cpp
            PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c"
        )
        set_source_files_properties(src/compute/kernels_avx512.cpp
            PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mfma"
        )
    elseif(MSVC)
        set_source_files_properties(src/compute/kernels_avx2.cpp
            PROPERTIES COMPILE_OPTIONS "/arch:AVX2"
        )
        set_source_files_properties(src/compute/kernels_avx512.cpp
            PROPERTIES COMPILE_OPTIONS "/arch:AVX512"
        )
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    list(APPEND SYNAPSE_SIMD_SOURCES
        src/compute/kernels_neon.cpp
    )
endif()

if(SYNAPSE_SIMD_SOURCES)
    add_library(synapse_simd_objs OBJECT ${SYNAPSE_SIMD_SOURCES})
    target_include_directories(synapse_simd_objs PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(synapse_simd_objs PRIVATE ${SYNAPSE_BASE_FLAGS})
endif()

add_library(synapse_core STATIC ${SYNAPSE_CORE_SOURCES})
if(TARGET synapse_simd_objs)
    target_sources(synapse_core PRIVATE $<TARGET_OBJECTS:synapse_simd_objs>)
endif()
target_include_directories(synapse_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(synapse_core PRIVATE ${SYNAPSE_BASE_FLAGS})

if(WIN32)
    target_link_libraries(synapse_core PRIVATE psapi)
endif()

if(TARGET synapse_simd_objs)
    set(SYNAPSE_SYMBOL_CHECK_ARGS
        "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/check_symbols.py"
        --prefix synapse_
    )
    if(MSVC)
        list(APPEND SYNAPSE_SYMBOL_CHECK_ARGS --tool dumpbin)
    elseif(CMAKE_NM)
        list(APPEND SYNAPSE_SYMBOL_CHECK_ARGS --tool nm --nm "${CMAKE_NM}")
    endif()

    add_custom_command(
        TARGET synapse_core
        POST_BUILD
        COMMAND ${SYNAPSE_SYMBOL_CHECK_ARGS} $<TARGET_OBJECTS:synapse_simd_objs>
        COMMENT "Checking SIMD object symbol isolation"
        VERBATIM
        COMMAND_EXPAND_LISTS
    )
endif()

add_executable(synapse
    src/main.cpp
)
target_link_libraries(synapse PRIVATE synapse_core)
target_compile_options(synapse PRIVATE ${SYNAPSE_BASE_FLAGS})

enable_testing()
add_executable(synapse_tests
    tests/test_main.cpp
    tests/test_arena_tensor.cpp
    tests/test_gguf_loader.cpp
    tests/test_model_state.cpp
    tests/test_ops_parity.cpp
)
target_link_libraries(synapse_tests PRIVATE synapse_core)
target_compile_options(synapse_tests PRIVATE ${SYNAPSE_BASE_FLAGS})

add_test(NAME synapse_unit_tests COMMAND synapse_tests)
