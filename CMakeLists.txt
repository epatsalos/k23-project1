cmake_minimum_required(VERSION 3.16)
project(image_search LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find OpenMP
find_package(OpenMP REQUIRED)

find_package(OpenCV REQUIRED)

include_directories(
    include
    ${OpenCV_INCLUDE_DIRS}
)

add_executable(search-hp
    src/main.cpp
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

target_link_libraries(search-hp
    PRIVATE
    ${OpenCV_LIBS}
    OpenMP::OpenMP_CXX
)