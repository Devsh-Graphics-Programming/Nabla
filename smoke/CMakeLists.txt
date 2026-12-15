cmake_minimum_required(VERSION 4.2.0)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_CONFIGURATION_TYPES Release Debug RelWithDebInfo)

add_compile_options(
    /Gm-
    /bigobj 
    /Zc:wchar_t
    /Zc:preprocessor
    /Zc:inline
    /Zc:forScope

    $<$<CONFIG:Debug,RelWithDebInfo>:/GF>
)

set(CMAKE_SYSTEM_VERSION 10.0)
project(NablaSmoke CXX)
include(${CMAKE_CURRENT_LIST_DIR}/NablaSmokeTests.cmake)

# default hint for our CI, normally it needs to be path to package's directory where all autogen config .cmake scripts are
set(PACKAGE_CONFIG_SEARCH_PATHS ${CMAKE_CURRENT_LIST_DIR}/build-ct/install/cmake ${PACKAGE_CONFIG_SEARCH_PATH_HINTS})
set(NABLA_FIND_PACKAGE_VERBOSE ON)
find_package(Nabla REQUIRED CONFIG COMPONENTS Core NSC
    PATHS ${PACKAGE_CONFIG_SEARCH_PATHS}
)


add_executable(nsc_smoke nsc.cpp)
target_link_libraries(nsc_smoke PRIVATE Nabla::Nabla)

NBL_CREATE_NSC_COMPILE_RULES(
    TARGET smoke_shaders
    LINK_TO nsc_smoke
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders"
    MOUNT_POINT_DEFINE NBL_SMOKE_SHADER_MOUNT_POINT
    OUTPUT_VAR smoke_shader_keys
    INCLUDE nsc_keys.hpp
    NAMESPACE nbl::smoke::builtin
    INPUTS [=[
        [{
            "INPUT": "nsc.hlsl",
            "KEY": "nsc.hlsl",
            "COMPILE_OPTIONS": ["-E", "main", "-T", "cs_6_7"]
        }]
    ]=]
)
NBL_CREATE_RESOURCE_ARCHIVE(
    TARGET smoke_shader_archive
    LINK_TO nsc_smoke
    BIND "${CMAKE_CURRENT_BINARY_DIR}/shaders"
    NAMESPACE nbl::smoke::builtin
    BUILTINS ${smoke_shader_keys}
)

add_executable(smoke main.cpp pch.hpp cdb.ps1)
target_link_libraries(smoke PRIVATE Nabla::Nabla)
target_compile_definitions(smoke PRIVATE _AFXDLL)
target_precompile_headers(smoke PRIVATE pch.hpp)

set(NBL_SMOKE_FLOW "CONFIGURE_ONLY" CACHE STRING "Smoke runtime flow: MINIMALISTIC, CONFIGURE_ONLY or BUILD_ONLY")
set_property(CACHE NBL_SMOKE_FLOW PROPERTY STRINGS MINIMALISTIC CONFIGURE_ONLY BUILD_ONLY)
string(TOUPPER "${NBL_SMOKE_FLOW}" NBL_SMOKE_FLOW)
message(STATUS "Smoke runtime flow: ${NBL_SMOKE_FLOW}")
option(NBL_SMOKE_INSTALL_SELFTEST "Install smoke with CTest metadata and run tests from install tree" ON)

if(NBL_SMOKE_FLOW STREQUAL "MINIMALISTIC")
    message(STATUS "Smoke minimalistic flow uses only package default runtime lookup")
elseif(NBL_SMOKE_FLOW STREQUAL "CONFIGURE_ONLY")
    nabla_setup_runtime_modules(
        TARGETS smoke
        RUNTIME_MODULES_SUBDIR "Libraries"
        MODE CONFIGURE_TIME
        INSTALL_RULES ON
    )
elseif(NBL_SMOKE_FLOW STREQUAL "BUILD_ONLY")
    nabla_setup_runtime_modules(
        TARGETS smoke
        RUNTIME_MODULES_SUBDIR "Libraries"
        MODE BUILD_TIME
        INSTALL_RULES ON
    )
else()
    message(FATAL_ERROR "Invalid NBL_SMOKE_FLOW='${NBL_SMOKE_FLOW}'")
endif()

set(CMAKE_CTEST_ARGUMENTS --verbose)
enable_testing()
add_test(NAME NBL_INSTALL_NSC_COMPILE_ARCHIVE COMMAND nsc_smoke)

set(NBL_SMOKE_TEST_ENVIRONMENT 
    NBL_EXPLICIT_MODULE_LOAD_LOG=1 
    NBL_EXPLICIT_MODULE_REQUEST_LOG=1
)

option(ENABLE_CRASH_HANDLER "Enable crash handler" ON)

nabla_smoke_add_install_load_api_test(
    TEST_NAME NBL_INSTALL_LOAD_API
    EXE_PATH "$<TARGET_FILE:smoke>"
    CRASH_HANDLER_SCRIPT "$<SHELL_PATH:${CMAKE_CURRENT_LIST_DIR}/cdb.ps1>"
    ENABLE_CRASH_HANDLER ${ENABLE_CRASH_HANDLER}
    ENVIRONMENT "${NBL_SMOKE_TEST_ENVIRONMENT}"
)

if(NBL_SMOKE_INSTALL_SELFTEST)
    include(GNUInstallDirs)

    install(TARGETS smoke nsc_smoke
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )
    install(FILES "${CMAKE_CURRENT_LIST_DIR}/cdb.ps1"
        DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )

    set(_nbl_smoke_install_cmake_dir "${CMAKE_INSTALL_DATADIR}/nabla-smoke")
    install(FILES "${CMAKE_CURRENT_LIST_DIR}/NablaSmokeTests.cmake"
        DESTINATION "${_nbl_smoke_install_cmake_dir}"
    )

    set(NBL_SMOKE_INSTALL_CMAKE_DIR "${_nbl_smoke_install_cmake_dir}")
    configure_file(
        "${CMAKE_CURRENT_LIST_DIR}/CTestTestfile.install.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/CTestTestfile.install.cmake"
        @ONLY
    )
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/CTestTestfile.install.cmake"
        DESTINATION "."
        RENAME "CTestTestfile.cmake"
    )
endif()
