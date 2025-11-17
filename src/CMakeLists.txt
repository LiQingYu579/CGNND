cmake_minimum_required(VERSION 3.13)
project(llvm-cpg)

# 查找 LLVM 并配置
find_package(LLVM REQUIRED CONFIG)
message(STATUS "Found LLVM ${LLVM_PACKAGE_VERSION}")
message(STATUS "LLVM_LIBS: ${LLVM_LIBS}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
include(AddLLVM)

# 包含 LLVM 头文件
include_directories(
    ${LLVM_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
add_definitions(${LLVM_DEFINITIONS})

file(GLOB SOURCES src/*.cpp)

add_executable(llvm-cpg main.cpp ${SOURCES})

# 链接 LLVM 核心库
llvm_map_components_to_libnames(LLVM_LIBS core irreader support asmparser)


target_link_libraries(llvm-cpg PRIVATE ${LLVM_LIBS})


