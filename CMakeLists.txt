# CTest registration only. Cargo builds the solver and CLI.
cmake_minimum_required(VERSION 3.15)
project(HiGHSRustCliTests LANGUAGES NONE)
enable_testing()

set(HIGHS_RUST_CLI "${CMAKE_CURRENT_SOURCE_DIR}/target/release/highs-rs" CACHE FILEPATH "Rust CLI to test")
if(NOT EXISTS "${HIGHS_RUST_CLI}")
  message(FATAL_ERROR "Build highs-rs with Cargo before configuring CLI tests")
endif()
add_executable(highs-bin IMPORTED)
set_property(TARGET highs-bin PROPERTY IMPORTED_LOCATION "${HIGHS_RUST_CLI}")

file(WRITE "${CMAKE_BINARY_DIR}/testoptions.txt" "mip_rel_gap=0.0\nmip_abs_gap=0.0\n")
include(check/cli-tests.cmake)
