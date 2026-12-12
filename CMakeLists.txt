cmake_minimum_required(VERSION 3.18)

project(RealTimeImageFilter LANGUAGES CXX CUDA)

set(CMAKE_CUDA_ARCHITECTURES 87)

find_package(OpenCV REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(OpenGL REQUIRED)
find_package(glfw3 REQUIRED)
find_package(GLEW REQUIRED)
find_package(glm REQUIRED)

add_executable(image_filter src/main.cpp src/cuda_image_processor.cu src/opengl_renderer.cpp src/cuda_opengl_interop.cpp src/camera_capture.cpp)

target_include_directories(image_filter PRIVATE include ${OpenCV_INCLUDE_DIRS})

target_link_libraries(image_filter PRIVATE ${OpenCV_LIBS} CUDA::cudart OpenGL::GL glfw GLEW::GLEW glm::glm)
