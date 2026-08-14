#!/usr/bin/env python3
"""在自主探索完成或用户手动请求时导出 Voxblox 三维重建结果。"""

import json
import os
import threading
from datetime import datetime, timezone

import rospy
from std_msgs.msg import Bool, String
from std_srvs.srv import Empty, Trigger, TriggerResponse
from voxblox_msgs.srv import FilePath


class VoxbloxMapExporter:
    def __init__(self):
        self.output_dir = os.path.abspath(
            os.path.expanduser(rospy.get_param("~output_dir"))
        )
        self.auto_export = bool(rospy.get_param("~auto_export", True))
        self.voxel_size = float(rospy.get_param("~voxel_size", 0.12))
        self.source_scene = rospy.get_param("~source_scene", "unknown")
        self.save_map_service = rospy.get_param(
            "~save_map_service", "/voxblox_node/save_map"
        )
        self.generate_mesh_service = rospy.get_param(
            "~generate_mesh_service", "/voxblox_node/generate_mesh"
        )
        self.service_timeout = float(rospy.get_param("~service_timeout", 20.0))
        self.lock = threading.Lock()
        self.exported = False

        os.makedirs(self.output_dir, exist_ok=True)
        self.status_pub = rospy.Publisher(
            "/tabv/reconstruction/status", String, queue_size=1, latch=True
        )
        self.save_service = rospy.Service(
            "/tabv/reconstruction/save", Trigger, self.handle_save
        )
        rospy.Subscriber(
            rospy.get_param("~completion_topic", "/duplex_mapping/completed"),
            Bool,
            self.handle_completion,
            queue_size=1,
        )
        self.publish_status("ready", "等待重建数据")

    def publish_status(self, state, detail, files=None):
        payload = {"state": state, "detail": detail}
        if files:
            payload["files"] = files
        self.status_pub.publish(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        )

    def handle_completion(self, message):
        if not (self.auto_export and message.data):
            return
        # 完成话题是锁存的，节点重启后会再次收到；成功导出一次后不重复覆盖。
        with self.lock:
            if self.exported:
                return
        rospy.loginfo("复式探索完成，开始导出 TABV/Voxblox 三维重建。")
        self.export("autonomous_completion")

    def handle_save(self, _request):
        success, detail = self.export("manual_request")
        return TriggerResponse(success=success, message=detail)

    def export(self, reason):
        with self.lock:
            self.publish_status("exporting", "正在生成网格并保存 TSDF 地图")
            map_path = os.path.join(self.output_dir, "tabv_reconstruction.vxblx")
            mesh_path = os.path.join(self.output_dir, "tabv_reconstruction.ply")
            try:
                rospy.wait_for_service(
                    self.save_map_service, timeout=self.service_timeout
                )
                rospy.wait_for_service(
                    self.generate_mesh_service, timeout=self.service_timeout
                )
                save_map = rospy.ServiceProxy(self.save_map_service, FilePath)
                generate_mesh = rospy.ServiceProxy(
                    self.generate_mesh_service, Empty
                )

                # 先冻结一份原生 TSDF，再让 Marching Cubes 基于当前全部块生成 PLY。
                save_map(file_path=map_path)
                generate_mesh()
                missing = [
                    path for path in (map_path, mesh_path) if not os.path.isfile(path)
                ]
                if missing:
                    raise RuntimeError("导出服务返回后文件不存在: %s" % ", ".join(missing))

                metadata = {
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "reason": reason,
                    "algorithm": "Voxblox TSDF + Marching Cubes",
                    "voxel_size_m": self.voxel_size,
                    "world_frame": "odom",
                    "source_scene": self.source_scene,
                    "map_file": os.path.basename(map_path),
                    "mesh_file": os.path.basename(mesh_path),
                }
                metadata_path = os.path.join(self.output_dir, "metadata.json")
                temporary_path = metadata_path + ".tmp"
                with open(temporary_path, "w", encoding="utf-8") as stream:
                    json.dump(metadata, stream, ensure_ascii=False, indent=2)
                    stream.write("\n")
                os.replace(temporary_path, metadata_path)

                self.exported = True
                files = [map_path, mesh_path, metadata_path]
                detail = "重建已导出到 %s" % self.output_dir
                self.publish_status("saved", detail, files)
                rospy.loginfo(detail)
                return True, detail
            except (rospy.ROSException, rospy.ServiceException, OSError, RuntimeError) as error:
                detail = "重建导出失败: %s" % error
                self.publish_status("error", detail)
                rospy.logerr(detail)
                return False, detail


def main():
    rospy.init_node("voxblox_map_exporter")
    VoxbloxMapExporter()
    rospy.spin()


if __name__ == "__main__":
    main()
