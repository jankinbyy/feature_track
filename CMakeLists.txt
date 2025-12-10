project(featrue_tracker)
set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_CXX_FLAGS "-std=c++17")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -fPIC")
find_package(Eigen3 REQUIRED)
include_directories(${EIGEN3_INCLUDE_DIR})
message(${EIGEN3_INCLUDE_DIR})
# 添加头文件
find_package(Boost REQUIRED COMPONENTS filesystem program_options system)
include_directories(${Boost_INCLUDE_DIRS})

find_package(OpenCV REQUIRED)
find_package(Ceres REQUIRED)
add_subdirectory(camera_models)
include_directories(${CERES_INCLUDE_DIRS})
include_directories( ${OpenCV_INCLUDE_DIRS} 
  "camera_models/include"
  ./include
)
set(ONNXRUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/onnxruntime-linux-x64-1.18.0")
set(ONNXRUNTIME_INCLUDE_DIRS ${ONNXRUNTIME_ROOT}/include)
if (CMAKE_SYSTEM_NAME MATCHES "Linux")
    message(STATUS "Running on Linux")
    set(ONNXRUNTIME_LIBS ${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so)
endif ()
include_directories(
        ${ONNXRUNTIME_INCLUDE_DIRS}
        ${CMAKE_CURRENT_SOURCE_DIR}/xfeat_onnx/src
        ${EIGEN3_INCLUDE_DIRS}
)
set(LIBS
    ${OpenCV_LIBS}
    ${ONNXRUNTIME_LIBS}
)

aux_source_directory(./src SRC_LIST)
file(GLOB_RECURSE SRC
  xfeat_onnx/src/*.cc
  xfeat_onnx/src/*.cpp
  xfeat_onnx/src/*.h
  xfeat_onnx/src/*.hpp
)

add_executable(featrue_tracker featrue_tracker.cpp ${SRC_LIST} ${SRC})
target_link_libraries(featrue_tracker  camera_models ${Eigen_LIBS} ${Boost_LIBRARIES} ${OpenCV_LIBS} ${CERES_LIBRARIES} ${LIBS})
