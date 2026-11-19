cmake_minimum_required(VERSION 3.25)
project(sensenova LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_ARCHITECTURES 120a)
find_package(OpenSSL REQUIRED)
set(ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../..)
add_library(sensenova-weights STATIC checkpoint.cpp fused_attention.cu prefill_projection.cu w4a4_prefill.cu
    ${ROOT}/src/model/safetensors.cpp ${ROOT}/src/platform/mapped_file_posix.cpp
    ${ROOT}/src/util/json.cpp ${ROOT}/src/cuda/nvfp4/sm120_layout.cpp
    ${ROOT}/src/cuda/nvfp4/sm120.cu ${ROOT}/src/cuda/nvfp4/reference.cu)
target_include_directories(sensenova-weights PUBLIC ${ROOT}/src ${ROOT}/include ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_include_directories(sensenova-weights PRIVATE
    ${ROOT}/third_party/cutlass/include ${ROOT}/third_party/cutlass/tools/util/include
    ${ROOT}/third_party/cutlass/examples/41_fused_multi_head_attention)
target_compile_options(sensenova-weights PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
target_link_libraries(sensenova-weights PRIVATE OpenSSL::Crypto)
add_executable(sensenova-run engine.cu)
target_link_libraries(sensenova-run PRIVATE sensenova-weights)
add_executable(sensenova-validation EXCLUDE_FROM_ALL validation.cu)
target_link_libraries(sensenova-validation PRIVATE sensenova-weights)
add_executable(sensenova-mtp-schedule-test EXCLUDE_FROM_ALL test_mtp_schedule.cpp)
