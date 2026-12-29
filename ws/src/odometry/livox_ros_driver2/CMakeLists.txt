cmake_minimum_required(VERSION 3.8)
project(livox_ros_driver2)

# Only the message definitions of Livox's driver (https://github.com/Livox-SDK/livox_ros_driver2),
# which FAST-LIO needs to build even with other lidars. No driver, no Livox SDK.
find_package(ament_cmake REQUIRED)
find_package(std_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  msg/CustomPoint.msg
  msg/CustomMsg.msg
  DEPENDENCIES std_msgs)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
