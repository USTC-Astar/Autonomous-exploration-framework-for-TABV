cmake_minimum_required(VERSION 3.0.2)
project(tabv_voxblox_reconstruction)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  std_srvs
  voxblox_msgs
)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/voxblox_map_exporter.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY config launch rviz
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

if(CATKIN_ENABLE_TESTING)
  catkin_add_nosetests(test/test_integration_contract.py)
endif()
