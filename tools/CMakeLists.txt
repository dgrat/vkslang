# SPIR-V reflection tool generating typed C++ kernel headers.
add_executable(spv_header_gen spv_header_gen.cpp)
add_executable(vkslang::spv_header_gen ALIAS spv_header_gen)
target_compile_features(spv_header_gen PRIVATE cxx_std_23)
target_compile_options(spv_header_gen PRIVATE ${_VKSLANG_WARN_FLAGS})
