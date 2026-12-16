cmake_minimum_required(VERSION 3.16)
project(dip_week11_gamma_histeq LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED)
message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV dir    : ${OpenCV_DIR}")

function(add_dip_executable target_name source_file)
    add_executable(${target_name} ${source_file})
    target_include_directories(${target_name} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${OpenCV_INCLUDE_DIRS}
    )
    target_link_libraries(${target_name} PRIVATE ${OpenCV_LIBS})
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /utf-8)
        file(GLOB OPENCV_RUNTIME_DLLS "${OpenCV_DIR}/../bin/opencv_world4*.dll")
        if(OPENCV_RUNTIME_DLLS)
            add_custom_command(TARGET ${target_name} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    ${OPENCV_RUNTIME_DLLS}
                    "$<TARGET_FILE_DIR:${target_name}>")
        endif()
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra)
    endif()
endfunction()

add_dip_executable(ex1_gamma src/ex1_gamma.cpp)
add_dip_executable(ex2_hist_eq src/ex2_hist_eq.cpp)
add_dip_executable(ex3_hidden_text src/ex3_hidden_text.cpp)
