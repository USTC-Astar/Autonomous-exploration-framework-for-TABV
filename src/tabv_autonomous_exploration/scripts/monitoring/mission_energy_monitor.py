#!/usr/bin/env python3
import json
import time

import rospy
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32, String

from tabv_autonomous_exploration.mission_models import EnergyModel


class EnergyMonitor:
    def __init__(self):
        self.model = EnergyModel(
            ground_idle_w=rospy.get_param("~ground_idle_w", 8.0),
            ground_move_w=rospy.get_param("~ground_move_w", 18.0),
            hover_w=rospy.get_param("~hover_w", 60.0),
            flight_move_w=rospy.get_param("~flight_move_w", 72.0),
            battery_wh=rospy.get_param("~battery_wh", 29.97),
        )
        self.mode = "ground"
        self.moving = False
        self.last_time = time.monotonic()
        self.used_wh = float(rospy.get_param("~initial_used_wh", 0.0))
        self.state_pub = rospy.Publisher("/energy/status", String, queue_size=1, latch=True)
        self.soc_pub = rospy.Publisher("/energy/state_of_charge", Float32, queue_size=1, latch=True)
        rospy.Subscriber("/bimodal/mode", String, self.mode_callback, queue_size=1)
        rospy.Subscriber("/odom", Odometry, self.odom_callback, queue_size=1)
        rospy.Timer(rospy.Duration(0.2), self.timer_callback)

    def mode_callback(self, msg):
        self.integrate()
        self.mode = msg.data.strip().lower()

    def odom_callback(self, msg):
        velocity = msg.twist.twist
        self.moving = abs(velocity.linear.x) + abs(velocity.linear.y) + abs(velocity.linear.z) > 0.03

    def power(self):
        if self.mode in ("flight", "takeoff", "landing"):
            return self.model.flight_move_w if self.moving else self.model.hover_w
        return self.model.ground_move_w if self.moving else self.model.ground_idle_w

    def integrate(self):
        now = time.monotonic()
        duration = max(0.0, now - self.last_time)
        self.used_wh += self.power() * duration / 3600.0
        self.last_time = now

    def timer_callback(self, _event):
        self.integrate()
        remaining = max(0.0, self.model.battery_wh - self.used_wh)
        soc = remaining / self.model.battery_wh
        self.soc_pub.publish(Float32(data=soc))
        self.state_pub.publish(json.dumps({
            "mode": self.mode,
            "power_w": self.power(),
            "used_wh": round(self.used_wh, 4),
            "remaining_wh": round(remaining, 4),
            "soc": round(soc, 4),
        }, separators=(",", ":")))


def main():
    rospy.init_node("mission_energy_monitor")
    EnergyMonitor()
    rospy.spin()


if __name__ == "__main__":
    main()
