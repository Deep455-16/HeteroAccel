# apps/hydroxl-cli/CMakeLists.txt
# Native HydroXL standalone CLI executable linked against HeteroAccel runtime libraries.

add_executable(hydroxl-cli
    src/main.cpp
    src/config.cpp
    src/terminal.cpp
    src/commands.cpp
    src/benchmark.cpp
    src/update.cpp
    src/monitor.cpp
    src/chat.cpp
)

target_include_directories(hydroxl-cli PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(hydroxl-cli PRIVATE
    agr_orchestration
    agr_generation
    agr_hydroxl
    agr_core
    agr_bench
)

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

target_compile_definitions(hydroxl-cli PRIVATE
    HYDROXL_CLI_VERSION="${PROJECT_VERSION}"
    HYDROXL_GIT_COMMIT="${HYDROXL_GIT_COMMIT}"
)

# Output directly to ${CMAKE_BINARY_DIR}/hydroxl-cli so ./hydroxl launcher finds it reliably.
set_target_properties(hydroxl-cli PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

if(AGR_HAVE_SHADER_COMPILER)
    add_custom_command(TARGET hydroxl-cli POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:hydroxl-cli>/shaders"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_BINARY_DIR}/shaders" "$<TARGET_FILE_DIR:hydroxl-cli>/shaders"
        VERBATIM
    )
endif()
