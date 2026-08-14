#!/usr/bin/env python3
import json
import math
import os
import time
from dataclasses import dataclass


ROOM_OBJECT_WEIGHTS = {
    "living_room": {"couch": 3.0, "tv": 2.5, "chair": 0.5, "dining table": 0.3},
    "bedroom": {"bed": 4.0, "clock": 0.4, "chair": 0.3},
    "kitchen": {"refrigerator": 3.5, "oven": 3.0, "sink": 2.0, "microwave": 1.5},
    "dining_room": {"dining table": 3.0, "chair": 1.0, "bowl": 0.6},
    "bathroom": {"toilet": 4.0, "sink": 1.5},
}


@dataclass
class EnergyModel:
    ground_idle_w: float = 8.0
    ground_move_w: float = 18.0
    hover_w: float = 60.0
    flight_move_w: float = 72.0
    battery_wh: float = 29.97
    ground_speed: float = 0.9
    flight_speed: float = 1.5
    vertical_speed: float = 0.5
    takeoff_height: float = 0.7
    mode_switch_penalty_s: float = 2.0

    def ground_leg(self, distance_m):
        duration = max(0.0, distance_m) / max(self.ground_speed, 1e-6)
        return self._result(duration, self.ground_move_w, 0)

    def flight_leg(self, distance_m, vertical_m=0.0, switches=2):
        horizontal_time = max(0.0, distance_m) / max(self.flight_speed, 1e-6)
        vertical_time = max(0.0, vertical_m) / max(self.vertical_speed, 1e-6)
        duration = horizontal_time + vertical_time + switches * self.mode_switch_penalty_s
        powered_time = horizontal_time + vertical_time
        energy_wh = powered_time * self.flight_move_w / 3600.0
        energy_wh += switches * self.mode_switch_penalty_s * self.hover_w / 3600.0
        return self._dict(duration, energy_wh, switches)

    def route_score(self, route, time_weight=0.35, energy_weight=0.45,
                    risk_weight=0.15, switch_weight=0.05):
        battery_fraction = route["energy_wh"] / max(self.battery_wh, 1e-6)
        return (
            energy_weight * battery_fraction
            + time_weight * route["duration_s"] / 60.0
            + risk_weight * route.get("risk", 0.0)
            + switch_weight * route.get("switches", 0)
        )

    def _result(self, duration, power, switches):
        return self._dict(duration, duration * power / 3600.0, switches)

    @staticmethod
    def _dict(duration, energy_wh, switches):
        return {"duration_s": duration, "energy_wh": energy_wh, "switches": switches}


class RoomEvidence:
    def __init__(self):
        self.scores = {}
        self.object_names = set()
        self.observations = 0

    def observe(self, object_name, confidence=1.0):
        contributed = False
        for room_name, weights in ROOM_OBJECT_WEIGHTS.items():
            increment = weights.get(object_name, 0.0) * max(0.0, confidence)
            if increment > 0.0:
                self.scores[room_name] = min(18.0, self.scores.get(room_name, 0.0) + increment)
                contributed = True
        if contributed:
            self.object_names.add(object_name)
            self.observations += 1

    def classify(self):
        if not self.scores:
            return "unknown", 0.0
        ordered = sorted(self.scores.items(), key=lambda item: item[1], reverse=True)
        best_name, best_score = ordered[0]
        total = sum(max(0.0, score) for _, score in ordered)
        confidence = best_score / (total + 1.8) if total > 0.0 else 0.0
        if len(self.object_names) == 1:
            confidence *= 0.86
        confidence = min(0.92, confidence)
        if best_score < 1.2 or self.observations < 2 or confidence < 0.45:
            return "unknown", confidence
        return best_name, confidence


class CatMemory:
    def __init__(self, path, spatial_resolution=0.5, half_life_hours=72.0):
        self.path = os.path.expanduser(path)
        self.spatial_resolution = spatial_resolution
        self.half_life_s = half_life_hours * 3600.0
        self.cells = {}
        self.load()

    def _key(self, x, y, floor_id):
        return "%d:%d:%d" % (
            int(round(x / self.spatial_resolution)),
            int(round(y / self.spatial_resolution)),
            int(floor_id),
        )

    def observe(self, x, y, floor_id=0, confidence=1.0, stamp=None):
        stamp = time.time() if stamp is None else float(stamp)
        key = self._key(x, y, floor_id)
        cell = self.cells.setdefault(key, {"score": 0.0, "last_seen": stamp, "visits": 0})
        cell["score"] = self.decayed_score(cell, stamp) + max(0.0, confidence)
        cell["last_seen"] = stamp
        cell["visits"] += 1

    def ranked(self, now=None):
        now = time.time() if now is None else float(now)
        ranked = []
        for key, cell in self.cells.items():
            ix, iy, floor_id = (int(value) for value in key.split(":"))
            ranked.append({
                "x": ix * self.spatial_resolution,
                "y": iy * self.spatial_resolution,
                "floor": floor_id,
                "score": self.decayed_score(cell, now),
                "visits": cell["visits"],
            })
        return sorted(ranked, key=lambda item: item["score"], reverse=True)

    def decayed_score(self, cell, now):
        age = max(0.0, now - float(cell.get("last_seen", now)))
        return float(cell.get("score", 0.0)) * math.pow(0.5, age / max(self.half_life_s, 1.0))

    def save(self):
        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as stream:
            json.dump({"cells": self.cells}, stream, indent=2, sort_keys=True)

    def load(self):
        if not os.path.exists(self.path):
            return
        with open(self.path, "r", encoding="utf-8") as stream:
            self.cells = json.load(stream).get("cells", {})


class PersistentCell:
    def __init__(self, occupied_confirmations=4, free_confirmations=8):
        self.occupied_confirmations = occupied_confirmations
        self.free_confirmations = free_confirmations
        self.state = -1
        self.occupied_streak = 0
        self.free_streak = 0

    def update(self, occupied, dynamic=False):
        if dynamic:
            return self.state
        if occupied:
            self.occupied_streak += 1
            self.free_streak = 0
            if self.occupied_streak >= self.occupied_confirmations:
                self.state = 100
        else:
            self.free_streak += 1
            self.occupied_streak = 0
            if self.free_streak >= self.free_confirmations:
                self.state = 0
        return self.state
