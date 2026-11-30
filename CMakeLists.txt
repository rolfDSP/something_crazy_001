cmake_minimum_required(VERSION 3.20)
project(something_crazy_001 CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_library(colornamer src/ColorNamer.cpp)
target_include_directories(colornamer PUBLIC src)

add_executable(something_crazy_001 main.cpp)
target_link_libraries(something_crazy_001 PRIVATE colornamer)
# Absolute path to the trained model, so the program works from any working directory
target_compile_definitions(something_crazy_001 PRIVATE
        COLOR_MODEL_PATH="${CMAKE_SOURCE_DIR}/models/color_model.bin")

# Checks that the C++ tokenizer and network match the Python reference exactly
add_executable(colornamer_test tests/colornamer_test.cpp)
target_link_libraries(colornamer_test PRIVATE colornamer)
target_compile_definitions(colornamer_test PRIVATE
        COLOR_MODEL_PATH="${CMAKE_SOURCE_DIR}/models/color_model.bin"
        REFERENCE_PATH="${CMAKE_SOURCE_DIR}/models/reference_predictions.txt")

# Optional GUI viewer (GTK 4 / gtkmm-4.0). Skipped if gtkmm is not installed.
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(GTKMM4 IMPORTED_TARGET gtkmm-4.0)
endif()
if(GTKMM4_FOUND)
    add_executable(color_viewer gui/color_viewer.cpp)
    target_link_libraries(color_viewer PRIVATE colornamer PkgConfig::GTKMM4)
    target_compile_definitions(color_viewer PRIVATE
            COLOR_MODEL_PATH="${CMAKE_SOURCE_DIR}/models/color_model.bin")
else()
    message(STATUS "gtkmm-4.0 not found - color_viewer GUI will not be built "
                   "(install: sudo apt install libgtkmm-4.0-dev)")
endif()
