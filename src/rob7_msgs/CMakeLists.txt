cmake_minimum_required(VERSION 3.8)
project(rob7_msgs)
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/CustomGoal.msg" "msg/GoalArray.msg" "msg/CustomTeach.msg"
  DEPENDENCIES std_msgs geometry_msgs)
ament_package()
