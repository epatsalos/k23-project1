cmake_minimum_required(VERSION 3.20)
project(image_search LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Release optimizations (-O3)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

find_package(OpenCV REQUIRED)

add_executable(search-hp
    src/main.cpp
    src/sift_extractor.cpp
    src/config.cpp
    src/split_reader.cpp
    src/vocabulary.cpp
)

target_include_directories(search-hp PRIVATE include)
target_link_libraries(search-hp PRIVATE ${OpenCV_LIBS})