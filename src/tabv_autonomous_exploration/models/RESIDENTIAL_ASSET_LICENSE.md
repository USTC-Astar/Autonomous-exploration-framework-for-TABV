# Residential model assets

Directories named `aws_robomaker_residential_*` are selected textured assets from the
AWS RoboMaker Small House World asset set. The upstream AWS sample is distributed under
the Apache License 2.0. They are copied into this ROS package so Gazebo can load the
`tabv_duplex.world` scene offline without depending on another workspace.

The world geometry is copied from the local read-only `cat_tabv_topology_demo` project.
Autonomy code must not consume Gazebo model names, room labels, stair coordinates, or
fixed floor-height annotations.
