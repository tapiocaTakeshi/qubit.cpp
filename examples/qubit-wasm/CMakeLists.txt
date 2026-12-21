# WebAssembly build of Qubit Fox for the browser (see README.md)
set(TARGET qubit-wasm)
add_executable(${TARGET} qubit-wasm.cpp)
target_link_libraries(${TARGET} PRIVATE llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
if (EMSCRIPTEN)
    set_target_properties(${TARGET} PROPERTIES SUFFIX ".mjs")
    target_link_options(${TARGET} PRIVATE
        "-sMODULARIZE=1"
        "-sEXPORT_ES6=1"
        "-sEXPORT_NAME=createQubit"
        "-sENVIRONMENT=web,worker,node"
        "-sINITIAL_MEMORY=256MB"
        "-sSTACK_SIZE=1MB"
        "-sFORCE_FILESYSTEM=1"
        "-sEXPORTED_RUNTIME_METHODS=ccall,cwrap,UTF8ToString,FS"
        "-sEXPORTED_FUNCTIONS=_qubit_load,_qubit_start,_qubit_next,_qubit_n_generated,_malloc,_free")
endif()
