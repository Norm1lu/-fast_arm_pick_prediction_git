cmake_minimum_required(VERSION 3.8)
project(fast_arm_stem_learning)
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
ament_python_install_package(${PROJECT_NAME})
install(PROGRAMS learning_node.py DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS tools/train_batch.py tools/consolidate_training.py
  tools/train_incremental.py tools/train_group.py tools/train_scene_batch.py
  tools/scene_features.py tools/train_scene.py tools/export_mujoco_stems.py
  tools/audit_scene.py tools/audit_neighbour.py tools/evaluate_stem_extension.py
  tools/audit_extension_runtime.py DESTINATION lib/${PROJECT_NAME}/tools)
install(DIRECTORY fast_arm_picking fast_arm_fruit_perception DESTINATION lib/${PROJECT_NAME}
  FILES_MATCHING PATTERN "*.py" PATTERN "__pycache__" EXCLUDE)
install(DIRECTORY models DESTINATION lib/${PROJECT_NAME})
install(FILES README.md DESTINATION share/${PROJECT_NAME})
if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(stem_learning_regression tests TIMEOUT 90
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}
    ENV ROS_DOMAIN_ID=211 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1)
endif()
ament_package()
