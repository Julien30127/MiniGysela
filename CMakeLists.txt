cmake_minimum_required(VERSION 3.10)

project(MiniGysela VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)
find_package(Kokkos REQUIRED)


add_executable(vlasov_solver src/main.cpp)


target_include_directories(vlasov_solver PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/headers)


target_link_libraries(vlasov_solver PUBLIC OpenMP::OpenMP_CXX Kokkos::kokkos)

target_link_libraries(vlasov_solver PUBLIC fftw3 m)