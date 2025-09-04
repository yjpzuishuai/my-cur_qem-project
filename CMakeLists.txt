# CMake 最低版本要求
cmake_minimum_required(VERSION 3.16)

# 项目名称和 C++ 标准
project(MyQEMSimplifier)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# --- 引入依赖库 ---
# 将子模块目录添加到 CMake 的搜索路径
add_subdirectory(lib/eigen)

set(LIBIGL_PREVENT_FETCH_SUBMODULES ON CACHE BOOL "Prevent libigl from fetching its own submodules")

add_subdirectory(lib/libigl)

# --- 定义你的可执行文件 ---
# 添加你的源文件来生成可执行程序
add_executable(my_qem_simplifier src/mesh_operator.cpp)

# --- 链接库 ---
# 将你的程序链接到 libigl
# libigl 的 CMakeLists.txt 会创建一些 "target" 供我们链接
# - igl::core     : 核心算法 (大部分 header-only)
# - igl::opengl   : OpenGL 相关功能
# - igl::viewer   : 基于 GLFW 和 ImGui 的查看器
# - Eigen3::Eigen : Eigen 库
# 链接这些 target 会自动处理头文件路径和依赖关系
target_link_libraries(my_qem_simplifier PRIVATE
    igl::core
    Eigen3::Eigen
)