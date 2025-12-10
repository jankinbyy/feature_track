cmake_minimum_required(VERSION 3.5)
project(camera_models)

# if(NOT CMAKE_BUILD_TYPE)
#   set(CMAKE_BUILD_TYPE "Release")
# endif()
# set(CMAKE_CXX_FLAGS "-std=c++17")
# set(CMAKE_CXX_FLAGS_RELEASE "-O3 -fPIC")


message("=============================cameras_models=========================")
#add_definitions(-DUSE_ORIGIN_LIFTPROJECTIVE)

find_package(Boost REQUIRED COMPONENTS filesystem program_options system)
include_directories(${Boost_INCLUDE_DIRS})
message("VVVVVVVVVVVVVVVVVVVVVV", ${OpenCV_INCLUDE_DIRS} )

find_package(OpenCV REQUIRED)
if (OpenCV_CUDA_VERSION)
    add_definitions(-DCOMPILE_WITH_CUDA)
endif ()


# set(EIGEN_INCLUDE_DIR "/usr/local/include/eigen3")
find_package(Ceres REQUIRED)
include_directories(${CERES_INCLUDE_DIRS})

include_directories("include")

file(GLOB_RECURSE CAM_POSE_SRC "src/calc_cam_pose/*.c*")
if(BUILD_IN_DOCKER)
    add_library(camera_models SHARED
            src/chessboard/Chessboard.cc
            src/calib/CameraCalibration.cc
            src/camera_models/Camera.cc
            src/camera_models/CameraFactory.cc
            src/camera_models/CostFunctionFactory.cc
            src/camera_models/PinholeCamera.cc
            src/camera_models/PinholeFullCamera.cc
            src/camera_models/CataCamera.cc
            src/camera_models/EquidistantCamera.cc
            src/camera_models/ScaramuzzaCamera.cc
            src/sparse_graph/Transform.cc
            src/gpl/gpl.cc
            src/gpl/EigenQuaternionParameterization.cc
            ${CAM_POSE_SRC}
            )
else()
    add_library(camera_models
            src/chessboard/Chessboard.cc
            src/calib/CameraCalibration.cc
            src/camera_models/Camera.cc
            src/camera_models/CameraFactory.cc
            src/camera_models/CostFunctionFactory.cc
            src/camera_models/PinholeCamera.cc
            src/camera_models/PinholeFullCamera.cc
            src/camera_models/CataCamera.cc
            src/camera_models/EquidistantCamera.cc
            src/camera_models/ScaramuzzaCamera.cc
            src/sparse_graph/Transform.cc
            src/gpl/gpl.cc
            src/gpl/EigenQuaternionParameterization.cc
            ${CAM_POSE_SRC}
            )
endif()




# target_link_libraries(Calibrations ${Boost_LIBRARIES} ${OpenCV_LIBS} ${CERES_LIBRARIES})
target_link_libraries(camera_models ${Boost_LIBRARIES} ${OpenCV_LIBS} ${CERES_LIBRARIES})

get_target_property(IN_DIRS camera_models INCLUDE_DIRECTORIES)
list(REMOVE_ITEM IN_DIRS ${OpenCV_INCLUDE_DIRS})
set_target_properties(camera_models PROPERTIES INCLUDE_DIRECTORIES "${IN_DIRS}")

# set(OpenCV_INCLUDE_DIRS /usr/local/include)
target_include_directories( camera_models PUBLIC
    ${Boost_INCLUDE_DIRS}
    ${CERES_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS} 
    /usr/local/include/glog/
    include
)    
