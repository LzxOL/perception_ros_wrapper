set(SOURCES
        main.cpp
        apriltag_utils.cpp
        apriltag_detector.cpp
)
add_executable(test ${SOURCES})
target_link_libraries(test apriltag
        ${CMAKE_THREAD_LIBS_INIT}  m)
target_link_libraries(test ${OpenCV_LIBS})

install(TARGETS test DESTINATION bin)