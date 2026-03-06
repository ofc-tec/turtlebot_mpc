#!/usr/bin/env python3

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import Path


class PathDrawer(Node):

    def __init__(self):

        super().__init__('path_drawer')

        self.path = Path()
        self.path.header.frame_id = "map"

        self.sub_click = self.create_subscription(
            PointStamped,
            "/clicked_point",
            self.click_callback,
            10
        )

        self.pub_path = self.create_publisher(
            Path,
            "/drawn_plan",
            10
        )

        self.get_logger().info("Path drawer ready. Click in RViz to add points.")

    def click_callback(self, msg):

        pose = PoseStamped()

        pose.header.frame_id = "map"
        pose.header.stamp = self.get_clock().now().to_msg()

        pose.pose.position.x = msg.point.x
        pose.pose.position.y = msg.point.y
        pose.pose.position.z = msg.point.z

        pose.pose.orientation.w = 1.0

        self.path.poses.append(pose)

        self.path.header.stamp = pose.header.stamp

        self.pub_path.publish(self.path)

        self.get_logger().info(
            f"Point added ({msg.point.x:.2f}, {msg.point.y:.2f})"
        )


def main():

    rclpy.init()

    node = PathDrawer()

    rclpy.spin(node)

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()