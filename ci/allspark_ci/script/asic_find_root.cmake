# The ADK SDK is installed outside the toolchain sysroot.
list(APPEND CMAKE_FIND_ROOT_PATH "${ALLSPARK_RUNTIME_ROOT}")
list(REMOVE_DUPLICATES CMAKE_FIND_ROOT_PATH)
