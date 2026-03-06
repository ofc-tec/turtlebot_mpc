# TurtleBot MPC

ROS 2 package for path-following MPC using CasADi on TurtleBot.

------------------------------------------------------------
Requirements
------------------------------------------------------------

- Ubuntu  24
- ROS 2 Jazzy
- Python3
- CasADi

Install CasADi if needed:

pip3 install casadi


------------------------------------------------------------
Clone the repository
------------------------------------------------------------

Clone the package inside the src folder of your ROS2 workspace.

Example workspace:

~/turtlebot3_ws


Commands:

cd ~/turtlebot3_ws/src
git clone https://github.com/ofc-tec/turtlebot_mpc.git


------------------------------------------------------------
Build the workspace
------------------------------------------------------------

Go to the root of the workspace and build:

cd ~/turtlebot3_ws
colcon build


------------------------------------------------------------
Source the workspace
------------------------------------------------------------

After building, source the workspace:

source ~/turtlebot3_ws/install/setup.bash

If you open a new terminal, source it again.


------------------------------------------------------------
Run the MPC node
------------------------------------------------------------
terminal 1
ros2 run mpc_turtlebot path_mpc_casadi

terminal 2
ros2 run mpc_turtlebot path_drawer


------------------------------------------------------------
Topics used
------------------------------------------------------------

Subscriptions:

/drawn_plan   nav_msgs/Path  
/odom         nav_msgs/Odometry

Publications:

/cmd_vel      geometry_msgs/TwistStamped


------------------------------------------------------------
Notes
------------------------------------------------------------

The controller assumes:

- The path is expressed in the odom frame
- The robot provides odometry on /odom

Students are encouraged to experiment with:

- Horizon length N
- Q and R weights
- Path stride
- Lookahead
- Adding constraints


------------------------------------------------------------
Typical workflow
------------------------------------------------------------

Terminal 1:

cd ~/turtlebot3_ws
source install/setup.bash
ros2 run mpc_turtlebot path_mpc_casadi


------------------------------------------------------------
Repository
------------------------------------------------------------

https://github.com/ofc-tec/turtlebot_mpc
[![Watch the video](https://img.youtube.com/vi/nve8N6-VBs4/0.jpg)](https://youtu.be/nve8N6-VBs4)

