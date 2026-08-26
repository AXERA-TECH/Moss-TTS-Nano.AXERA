cmake_minimum_required(VERSION 3.13)
project(moss_tts_axmodel_cpp)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

if(NOT BSP_MSP_DIR)
    message(FATAL_ERROR "BSP_MSP_DIR is required; pass the AX650 BSP msp/out directory")
endif()

if(NOT EXISTS ${BSP_MSP_DIR})
    message(FATAL_ERROR "BSP_MSP_DIR not found: ${BSP_MSP_DIR}")
endif()

if(NOT ONNXRUNTIME_DIR)
    set(ONNXRUNTIME_DIR ${CMAKE_SOURCE_DIR}/third_party/onnxruntime)
endif()
if(NOT ONNXRUNTIME_INCLUDE_DIR)
    set(ONNXRUNTIME_INCLUDE_DIR ${ONNXRUNTIME_DIR}/include)
endif()
if(NOT ONNXRUNTIME_LIBRARY)
    set(ONNXRUNTIME_LIBRARY ${ONNXRUNTIME_DIR}/lib/libonnxruntime.so)
endif()

if(NOT EXISTS ${ONNXRUNTIME_INCLUDE_DIR}/onnxruntime/core/session/onnxruntime_cxx_api.h)
    message(FATAL_ERROR "ONNX Runtime headers not found: ${ONNXRUNTIME_INCLUDE_DIR}")
endif()

if(NOT EXISTS ${ONNXRUNTIME_LIBRARY})
    message(FATAL_ERROR "ONNX Runtime library not found: ${ONNXRUNTIME_LIBRARY}")
endif()

include_directories(${CMAKE_SOURCE_DIR})
include_directories(${CMAKE_SOURCE_DIR}/src)
include_directories(${BSP_MSP_DIR}/include)
include_directories(${ONNXRUNTIME_INCLUDE_DIR}/onnxruntime)
include_directories(${ONNXRUNTIME_INCLUDE_DIR}/onnxruntime/core/session)
link_directories(${BSP_MSP_DIR}/lib)

add_definitions(-DAX650)
add_compile_options(-O3 -flto -fvisibility=hidden -fdata-sections -ffunction-sections)

add_executable(moss_tts_axmodel
    moss_tts_axmodel.cpp
    src/engine_wrapper.cpp
    src/onnx_decode_wrapper.cpp
)

target_link_libraries(moss_tts_axmodel
    ax_sys
    ax_engine
    ax_interpreter
    ${ONNXRUNTIME_LIBRARY}
    pthread
    dl
    m
)

target_link_options(moss_tts_axmodel PRIVATE
    -flto
    -Wl,--gc-sections
    -Wl,--enable-new-dtags
    -Wl,--allow-shlib-undefined
)

set_target_properties(moss_tts_axmodel PROPERTIES
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
)
