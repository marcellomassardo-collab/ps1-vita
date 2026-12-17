cmake_minimum_required(VERSION 3.16)
set(CMAKE_TOOLCHAIN_FILE "$ENV{VITASDK}/share/vita.toolchain.cmake" CACHE PATH "toolchain")
project(ps1v C)
include("$ENV{VITASDK}/share/vita.cmake" REQUIRED)
set(VITA_APP_NAME "PS1 Vita")
set(VITA_TITLEID "PS1VITA01")
set(VITA_VERSION "01.01")
set(CORE "${CMAKE_SOURCE_DIR}/../pcsx_rearmed")
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -O3 -mcpu=cortex-a9 -mfpu=neon -Wall -Wno-unused-result")
set(PS1V_PAD 16 CACHE STRING "padding of the code segment (see src/pad.c)")
add_executable(ps1v src/main.c src/sbrk.c src/gpu_gxm.c src/video/gx.c src/pad.c)
set_source_files_properties(src/pad.c PROPERTIES COMPILE_DEFINITIONS PS1V_PAD=${PS1V_PAD})
target_include_directories(ps1v PRIVATE src "${CORE}/deps/libretro-common/include")
# weak stub for vitacompanion's second player (src/vitacompanion_stub.yml)
set(VCSTUB ${CMAKE_CURRENT_BINARY_DIR}/vcstub/libvitacompanion_kernel_stub_weak.a)
add_custom_command(OUTPUT ${VCSTUB}
  COMMAND ${VITA_LIBS_GEN} ${CMAKE_CURRENT_SOURCE_DIR}/src/vitacompanion_stub.yml ${CMAKE_CURRENT_BINARY_DIR}/vcstub
  COMMAND make -C ${CMAKE_CURRENT_BINARY_DIR}/vcstub
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/vitacompanion_stub.yml)
add_custom_target(vcstub DEPENDS ${VCSTUB})
add_dependencies(ps1v vcstub)
target_link_libraries(ps1v "${CORE}/pcsx_rearmed_libretro_vita.a"
  ${VCSTUB}
  vitashark SceShaccCgExt SceShaccCg_stub taihen_stub SceKernelDmacMgr_stub SceGxm_stub SceDisplay_stub SceCommonDialog_stub
  SceAppMgr_stub SceAppUtil_stub SceAudio_stub SceCtrl_stub SceTouch_stub ScePower_stub SceSysmodule_stub ScePvf_stub SceLibKernel_stub SceKernelThreadMgr_stub
  stdc++ pthread png16 z m c)
vita_create_self(eboot.bin ps1v UNSAFE)
vita_create_vpk(ps1-vita.vpk ${VITA_TITLEID} eboot.bin VERSION ${VITA_VERSION} NAME ${VITA_APP_NAME}
  FILE sce_sys/icon0.png sce_sys/icon0.png
  FILE sce_sys/livearea/contents/bg.png sce_sys/livearea/contents/bg.png
  FILE sce_sys/livearea/contents/startup.png sce_sys/livearea/contents/startup.png
  FILE sce_sys/livearea/contents/template.xml sce_sys/livearea/contents/template.xml)
