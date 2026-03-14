cmake_minimum_required(VERSION 3.15)
project(mycpp)


set(CMAKE_BUILD_TYPE Release)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++14 -fopenmp -g3 -O3")


find_package(Boost REQUIRED COMPONENTS system program_options)
find_package(OpenMP REQUIRED)
find_package(Eigen3 REQUIRED)

# First find Python3 to get the executable path
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

# Try to use pip-installed pybind11 first
execute_process(
  COMMAND ${Python3_EXECUTABLE} -m pybind11 --cmakedir
  OUTPUT_VARIABLE _PYBIND11_CMAKE_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE _PYBIND11_RESULT
)

if(_PYBIND11_RESULT EQUAL 0)
  message(STATUS "Using pip-installed pybind11 from: ${_PYBIND11_CMAKE_DIR}")
  list(APPEND CMAKE_PREFIX_PATH "${_PYBIND11_CMAKE_DIR}")
  find_package(pybind11 QUIET)
endif()

# If pip pybind11 wasn't found, fall back to system pybind11
if(NOT pybind11_FOUND)
  message(STATUS "Falling back to system pybind11")
  find_package(pybind11 REQUIRED)
endif()

include_directories(
  include
  ${BLAS_INCLUDE_DIR}
)

file(GLOB MY_SRC ${PROJECT_SOURCE_DIR}/src/*.cpp)

set(PYBIND11_CPP_STANDARD -std=c++14)

pybind11_add_module(mycpp src/app/pybind_api.cpp ${MY_SRC})
target_link_libraries(mycpp PRIVATE ${Boost_LIBRARIES} ${OpenMP_CXX_FLAGS} Eigen3::Eigen)