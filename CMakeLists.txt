cmake_minimum_required(VERSION 3.24)
project(metal-g4 LANGUAGES C CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -mcpu=native")
set(CMAKE_OBJCXX_FLAGS_RELEASE "-O3 -mcpu=native")
add_compile_options(-Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers)

# ---- Metal shaders -> one .metallib next to the binary ----
file(GLOB G4_METAL_SRC CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/kernels/*.metal)
file(GLOB G4_METAL_HDR CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/kernels/*.h)
set(G4_METALLIB ${CMAKE_BINARY_DIR}/metal-g4.metallib)
set(G4_AIR_FILES)
foreach(src ${G4_METAL_SRC})
  get_filename_component(name ${src} NAME_WE)
  set(air ${CMAKE_BINARY_DIR}/air/${name}.air)
  add_custom_command(
    OUTPUT ${air}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/air
    COMMAND xcrun -sdk macosx metal -std=metal4.0 -O3 -ffast-math -Wall
            -I ${CMAKE_SOURCE_DIR}/src/kernels -c ${src} -o ${air}
    DEPENDS ${src} ${G4_METAL_HDR}
    COMMENT "metal ${name}.metal")
  list(APPEND G4_AIR_FILES ${air})
endforeach()
add_custom_command(
  OUTPUT ${G4_METALLIB}
  COMMAND xcrun -sdk macosx metallib ${G4_AIR_FILES} -o ${G4_METALLIB}
  DEPENDS ${G4_AIR_FILES}
  COMMENT "metallib")
add_custom_target(g4_shaders ALL DEPENDS ${G4_METALLIB})

# ---- core library ----
add_library(g4core STATIC
  src/util/common.cpp
  src/util/json.cpp
  src/util/term.cpp
  src/model/config.cpp
  src/model/quant.cpp
  src/model/imatrix.cpp
  src/model/format.cpp
  src/model/tokenizer.cpp
  src/model/vision.cpp
  src/model/drafter.cpp
  src/vision/image.cpp
  src/vision/image_decode.mm
  src/convert/safetensors.cpp
  src/convert/hf.cpp
  src/convert/convert.cpp
  src/convert/quant_eval.cpp
  src/runtime/metal.mm
  src/runtime/engine.mm
  src/runtime/vision_tower.mm
  src/runtime/prompt_cache.cpp
  src/runtime/mtp_cpu.cpp
  src/runtime/spec.cpp
  src/server/chat_template.cpp
  src/server/http.cpp
  src/server/server.cpp
  src/server/dashboard.cpp
)
target_include_directories(g4core PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_compile_options(g4core PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
target_compile_definitions(g4core PUBLIC G4_METALLIB_PATH="${G4_METALLIB}" G4_ROOT_DIR="${CMAKE_SOURCE_DIR}")
target_link_libraries(g4core PUBLIC "-framework Foundation" "-framework Metal" "-framework Accelerate"
                      "-framework ImageIO" "-framework CoreGraphics" curl)
add_dependencies(g4core g4_shaders)

add_executable(metal-g4 src/main.cpp)
target_link_libraries(metal-g4 PRIVATE g4core)

add_executable(metal-g4-tests tests/test_main.mm)
target_link_libraries(metal-g4-tests PRIVATE g4core)
target_compile_options(metal-g4-tests PRIVATE -fobjc-arc)
