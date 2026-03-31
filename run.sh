#!/bin/bash

mkdir -p build && cd build
cmake ..
make
./vlasov_solver
cd ..