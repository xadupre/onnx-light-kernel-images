set(_wheel_sbom "${CMAKE_CURRENT_BINARY_DIR}/sbom.cdx.json")
set(_wheel_sbom_tool "${CMAKE_CURRENT_SOURCE_DIR}/tools/wheel_sbom.py")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/sbom.cdx.json" "${_wheel_sbom_tool}")

# A discovered OpenSSL/OpenMP installation is not necessarily linked into the
# extension. Inspect the onnx-light targets on the wheel's link path.
set(_sdk_links)
set(_sbom_args)
foreach(_target IN ITEMS onnx_light::lib_onnx_kernels onnx_light::lib_onnx_core
                         onnx_proto::lib_onnx_proto)
  get_target_property(_type ${_target} TYPE)
  if(_type STREQUAL "STATIC_LIBRARY" AND NOT _sbom_args)
    list(APPEND _sbom_args "--bundled-onnx-light=${onnx_light_VERSION}")
  endif()
  foreach(_property IN ITEMS LINK_LIBRARIES INTERFACE_LINK_LIBRARIES)
    get_target_property(_links ${_target} ${_property})
    if(_links)
      list(APPEND _sdk_links ${_links})
    endif()
  endforeach()
endforeach()
if(_sdk_links MATCHES "OpenSSL::(Crypto|SSL)")
  set(_openssl_version "${OpenSSL_VERSION}")
  if(NOT _openssl_version)
    set(_openssl_version "${OPENSSL_VERSION}")
  endif()
  list(APPEND _sbom_args "--openssl=${_openssl_version}")
endif()
if(_sdk_links MATCHES "OpenMP::OpenMP_CXX")
  set(_openmp_runtime "")
  foreach(_runtime IN LISTS OpenMP_CXX_LIB_NAMES)
    if(_runtime MATCHES "^(gomp|omp|iomp5|vcomp.*)$")
      set(_openmp_runtime "${_runtime}")
      break()
    endif()
  endforeach()
  list(APPEND _sbom_args "--openmp=${_openmp_runtime}")
endif()

execute_process(
    COMMAND "${Python_EXECUTABLE}" "${_wheel_sbom_tool}" generate
            "${_wheel_sbom}" "${SKBUILD_PROJECT_VERSION_FULL}"
            "${ONNX_LIGHT_VERSION}" "${nanobind_VERSION}" ${_sbom_args}
    COMMAND_ERROR_IS_FATAL ANY)
install(FILES "${_wheel_sbom}" DESTINATION "${SKBUILD_METADATA_DIR}/sboms")
