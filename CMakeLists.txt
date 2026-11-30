cmake_minimum_required(VERSION 3.24)
project(OOP_Labs CXX)

find_path(NLOHMANN_JSON_INCLUDE_DIR nlohmann/json.hpp)
if(NOT NLOHMANN_JSON_INCLUDE_DIR)
    message(FATAL_ERROR "nlohmann/json.hpp is required; install nlohmann-json with Homebrew")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_compile_options(-Wall -Wextra -Wpedantic)

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=address,undefined)
endif()

# ---------- core library ----------
add_library(core STATIC
    src/Dataset.cpp
    src/Matrix.cpp
    src/models/DecisionStump.cpp
    src/models/SplitFinder.cpp
    src/models/CartRegressor.cpp
    src/models/CartClassifier.cpp
    src/models/RandomForestRegressor.cpp
    src/models/RandomForestClassifier.cpp
    src/data/raw_dataset.cpp
    src/data/data_splitter.cpp
    src/data/dataset_metadata.cpp
    src/data/dataset_statistics.cpp
    src/data/prepare_data.cpp
    src/preprocessing/lab5_pipeline.cpp
    src/config/search_config.cpp
    src/config/preprocessing_config.cpp
    src/config/model_config.cpp
)
target_include_directories(core PUBLIC "${CMAKE_SOURCE_DIR}/include")
target_include_directories(core PUBLIC "${NLOHMANN_JSON_INCLUDE_DIR}")

# ---------- console apps ----------
add_executable(Lab1 src/Lab1.cpp)
target_link_libraries(Lab1 PRIVATE core)

add_executable(Lab2_star src/Lab2.cpp)
target_link_libraries(Lab2_star PRIVATE core)

add_executable(Lab3 src/Lab3.cpp)
target_link_libraries(Lab3 PRIVATE core)

add_executable(Lab4 src/Lab4.cpp)
target_link_libraries(Lab4 PRIVATE core)


add_executable(prepare_data apps/prepare_data/main.cpp)
target_link_libraries(prepare_data PRIVATE core)
add_executable(tune_model apps/tune_model/main.cpp)
target_link_libraries(tune_model PRIVATE core)
add_executable(evaluate_model apps/evaluate_model/main.cpp)
target_link_libraries(evaluate_model PRIVATE core)

# ---------- tests ----------
enable_testing()

set(TESTS
    binary_test
    column_type_test
    encoding_test
    missing_value_test
    quantile
    consistency_test
    stump_test
    matrix_slice_test
    split_finder_test
    cart_regressor_test
    cart_classifier_test
    random_forest_test
    split_weights_test
    lab5_test
    config_test
)

foreach(test_name IN LISTS TESTS)
    if(test_name STREQUAL "lab5_test")
        add_executable(${test_name} tests/unit/lab5_test.cpp)
    elseif(test_name STREQUAL "config_test")
        add_executable(${test_name} tests/unit/config_test.cpp)
    else()
        add_executable(${test_name} tests/${test_name}.cpp)
    endif()
    target_link_libraries(${test_name} PRIVATE core)
    target_compile_options(${test_name} PRIVATE -UNDEBUG)
    add_test(NAME ${test_name}
             COMMAND ${test_name}
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endforeach()
