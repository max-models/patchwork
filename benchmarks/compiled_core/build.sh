#!/usr/bin/env bash
# Build the C++ and Rust cores (single-threaded, tuned for this CPU).
set -euo pipefail
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -march=native -shared -fPIC -Wall -Wextra -o cpp/libschedule_cpp.so cpp/schedule.cpp
(cd rust && cargo build --release --quiet)
