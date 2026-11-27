cmake_minimum_required(VERSION 3.16)
project(image_search LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -Wall -Wextra")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native -fopenmp")

# Find required packages
find_package(OpenMP REQUIRED)
find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)

include_directories(
    include
    ${OpenCV_INCLUDE_DIRS}
)

# common executables (1st and 2nd assignment)
set(COMMON_SOURCES
    src/config.cpp
    src/split_reader.cpp
    src/sift_extractor.cpp
    src/vocabulary.cpp
    src/dataset_vectorizer.cpp
    src/exact_search.cpp
    src/lsh_search.cpp
    src/hypercube_search.cpp
    src/ivfflat_search.cpp
    src/ivfpq_search.cpp
)

# 1st assignment
add_executable(search-hp
    src/main.cpp
    ${COMMON_SOURCES}
)

target_link_libraries(search-hp
    PRIVATE
    ${OpenCV_LIBS}
    OpenMP::OpenMP_CXX
    Eigen3::Eigen
)

# 2nd assignment: verify executable
add_executable(verify
    src/verify_main.cpp
    ${COMMON_SOURCES}
    src/sift_matcher.cpp
    src/homography.cpp
    src/ransac.cpp
)

target_link_libraries(verify
    PRIVATE
    ${OpenCV_LIBS}
    OpenMP::OpenMP_CXX
    Eigen3::Eigen
)