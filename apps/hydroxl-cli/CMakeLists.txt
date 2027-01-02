# apps/hydroxl-cli/CMakeLists.txt
# Native HydroXL standalone CLI executable linked against HeteroAccel runtime libraries.

option(HYDROXL_PACKAGED "Build the CLI for a release package (updates from GitHub releases, not from Git)" OFF)
set(HYDROXL_VERSION_SUFFIX "" CACHE STRING "Pre-release suffix such as -nightly.202701010000")
set(HYDROXL_UPDATE_BASE_URL "" CACHE STRING "Release location override, used only by scripts/test_update_e2e.py")
set(HYDROXL_UPDATE_TEST_KEY "" CACHE STRING "Public key instead of release_keys.inc, used only by scripts/test_update_e2e.py")
if(HYDROXL_UPDATE_TEST_KEY AND NOT HYDROXL_UPDATE_BASE_URL MATCHES "^http://127\\.0\\.0\\.1:")
    message(FATAL_ERROR "HYDROXL_UPDATE_TEST_KEY is for tests with a release on this computer. A program for users must not trust it.")
endif()

set(HYDROXL_CLI_SOURCES
    src/main.cpp
    src/config.cpp
    src/home.cpp
    src/terminal.cpp
    src/commands.cpp
    src/backend_choice.cpp
    src/benchmark.cpp
    src/performance.cpp
    src/crypto.cpp
    src/hub.cpp
    src/subprocess.cpp
    src/update.cpp
    src/updater.cpp
    src/update_notice.cpp
    src/monitor.cpp
    src/chat.cpp
    src/model_library.cpp
    src/selector.cpp
    src/tui.cpp
)

# Windows then gives the program all names in UTF-8, so that a user or a folder may be called Jürgen or मॉडल.
if(MSVC)
    list(APPEND HYDROXL_CLI_SOURCES src/hydroxl.manifest)
endif()

execute_process(
    COMMAND git rev-parse --short HEAD
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE HYDROXL_GIT_COMMIT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)
if(NOT HYDROXL_GIT_COMMIT)
    set(HYDROXL_GIT_COMMIT "unknown")
endif()

function(hydroxl_configure_cli target)
    target_include_directories(${target} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/include
        ${llama_cpp_SOURCE_DIR}/vendor
    )
    target_link_libraries(${target} PRIVATE
        agr_orchestration
        agr_generation
        agr_hydroxl
        agr_core
        agr_bench
        agr_compat
    )
    target_compile_definitions(${target} PRIVATE
        HYDROXL_CLI_VERSION="${PROJECT_VERSION}${HYDROXL_VERSION_SUFFIX}"
        HYDROXL_GIT_COMMIT="${HYDROXL_GIT_COMMIT}"
        $<$<BOOL:${HYDROXL_PACKAGED}>:HYDROXL_PACKAGED>
        $<$<BOOL:${HYDROXL_UPDATE_BASE_URL}>:HYDROXL_UPDATE_BASE_URL="${HYDROXL_UPDATE_BASE_URL}">
        $<$<BOOL:${HYDROXL_UPDATE_TEST_KEY}>:HYDROXL_UPDATE_TEST_KEY="${HYDROXL_UPDATE_TEST_KEY}">
    )
endfunction()

add_executable(hydroxl-cli ${HYDROXL_CLI_SOURCES})
hydroxl_configure_cli(hydroxl-cli)

# Output directly to ${CMAKE_BINARY_DIR}/hydroxl-cli so ./hydroxl launcher finds it reliably.
set_target_properties(hydroxl-cli PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

# The same program under another name. `hydroxl update` builds and tests this one,
# so the installed executable is only replaced by a build known to work.
add_executable(hydroxl-cli-staged EXCLUDE_FROM_ALL ${HYDROXL_CLI_SOURCES})
hydroxl_configure_cli(hydroxl-cli-staged)
set_target_properties(hydroxl-cli-staged PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/update-staging>"
)

# The packaged program for the tests of first start, model search and update notice. Only it takes the address of the
# releases and the key from the environment.
if(BUILD_TESTING)
    add_executable(hydroxl-cli-package-test ${HYDROXL_CLI_SOURCES})
    hydroxl_configure_cli(hydroxl-cli-package-test)
    target_compile_definitions(hydroxl-cli-package-test PRIVATE HYDROXL_PACKAGED HYDROXL_UPDATE_URL_FOR_TESTS)
endif()

if(AGR_HAVE_SHADER_COMPILER)
    add_custom_command(TARGET hydroxl-cli POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:hydroxl-cli>/shaders"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_BINARY_DIR}/shaders" "$<TARGET_FILE_DIR:hydroxl-cli>/shaders"
        VERBATIM
    )
endif()
