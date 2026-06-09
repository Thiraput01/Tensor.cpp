cmake_minimum_required(VERSION 3.10.0)
project(mlp_cpp VERSION 0.1.0 LANGUAGES C CXX)

add_executable(mlp_cpp main.cpp)
target_compile_definitions(mlp_cpp PRIVATE MLP_CPP_SOURCE_DIR="${CMAKE_SOURCE_DIR}")