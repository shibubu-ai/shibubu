set(TARGET llama-moe-pred-fast)
add_executable(${TARGET} moe_pred_fast.cpp)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
