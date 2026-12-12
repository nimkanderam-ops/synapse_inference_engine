cmake_minimum_required(VERSION 3.16)
project(SynapseEngine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(SYNAPSE_BASE_FLAGS
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-O3 -Wall -Wextra -Wpedantic>
    $<$<CXX_COMPILER_ID:MSVC>:/O2 /W4>
)

set(SYNAPSE_CORE_SOURCES
    src/core/inference_engine.cpp
    src/core/linearlayer.cpp
    src/core/model.cpp
    src/core/modelfactory.cpp
    src/core/model_manager.cpp
    src/core/tensor.cpp
    src/core/tokenizer.cpp
    src/compute/kernels_scalar.cpp
)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    list(APPEND SYNAPSE_CORE_SOURCES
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
    list(APPEND SYNAPSE_CORE_SOURCES
        src/compute/kernels_neon.cpp
    )
endif()

add_library(synapse_core STATIC ${SYNAPSE_CORE_SOURCES})
target_include_directories(synapse_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(synapse_core PRIVATE ${SYNAPSE_BASE_FLAGS})

if(WIN32)
    target_link_libraries(synapse_core PRIVATE psapi)
endif()

add_executable(synapse
    src/main.cpp
    src/app/CLIApp.cpp
    src/app/output_generator.cpp
)
target_link_libraries(synapse PRIVATE synapse_core)
target_compile_options(synapse PRIVATE ${SYNAPSE_BASE_FLAGS})

enable_testing()
add_executable(synapse_tests
    tests/test_main.cpp
)
target_link_libraries(synapse_tests PRIVATE synapse_core)
target_compile_options(synapse_tests PRIVATE ${SYNAPSE_BASE_FLAGS})

add_test(NAME synapse_unit_tests COMMAND synapse_tests)
