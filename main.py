
import argparse
import csv
import importlib.metadata
import json
import math
import os
import sys
import time
from collections import defaultdict, deque
from types import SimpleNamespace

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.bot_sort import BOTSORT, BOTrack
from ultralytics.trackers.utils import matching
from ultralytics.trackers.utils.stracks import parse_bboxes, joint_stracks, sub_stracks
from ultralytics.trackers.basetrack import TrackState

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
VIDEO = os.path.join(DATA, "samples_data_vtest.avi")
MODEL = os.path.join(DATA, "yolo11s.pt")
REID_MODEL = os.path.join(DATA, "osnet_x0_25_msmt17.onnx")
OUT = os.path.join(ROOT, "output")
LINE_A, LINE_B = (380, 130), (380, 340)
TRAIL_LEN = 30
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ===== 1. 视频、画面和统计 =====

def open_video(path=VIDEO):
    """打开视频，返回 (cap, fps, w, h, 总帧数)。"""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or w <= 0 or h <= 0:
        cap.release()
        raise ValueError(f"无效的视频参数: {path}")
    return cap, fps, w, h, n


def make_writer(name, fps, w, h):
    """创建 mp4 输出，文件放在 output/ 下。"""
    path = os.path.join(OUT, name)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"无法创建输出视频: {path}")
    return writer


class Preview:
    """可选的连续播放窗口；关闭窗口、Q 或 Esc 都会结束当前处理。"""

    def __init__(self, name, enabled=False):
        self.name = name
        self.enabled = enabled
        self.opened = False

    def show(self, frame):
        if not self.enabled:
            return True
        if not self.opened:
            cv2.namedWindow(self.name, cv2.WINDOW_NORMAL)
            self.opened = True
        cv2.imshow(self.name, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            return False
        try:
            return cv2.getWindowProperty(self.name, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            return False

    def close(self):
        if self.opened:
            try:
                cv2.destroyWindow(self.name)
            except cv2.error:
                pass


def draw_boxes(frame, boxes, color, label=None):
    """boxes: [(x1, y1, x2, y2), ...]"""
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
    if label:
        put_text(frame, label, (10, 30))


def put_text(frame, text, org, color=(255, 255, 255), scale=0.8, thick=2):
    """带黑色描边的文字，在任何背景上都看得清。"""
    cv2.putText(frame, text, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(frame, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def _tag_rect(x1, ty, tw, th):
    return x1, ty - th - 6, x1 + tw + 8, ty + 3


def _overlap(a, b):
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def place_tags(frame, items, scale=0.5, filled=True, avoid=()):
    """批量画标签，避开已放标签和信息面板；移位标签用细线连接对应框。"""
    if not items:
        return
    h_img, w_img = frame.shape[:2]
    line = cv2.getTextSize("Ag", FONT, scale, 1)[0][1] + 10
    placed = [tuple(int(v) for v in r) for r in avoid]
    order = sorted(range(len(items)), key=lambda i: int(items[i][0][1]))
    for oi in order:
        box, text, color = items[oi]
        anchor_x, anchor_y = int(box[0]), int(box[1])
        tw, th = cv2.getTextSize(text, FONT, scale, 1)[0]
        chosen = None
        for shift_x in (0, -tw // 2, tw // 2):
            x1 = max(0, min(anchor_x + shift_x, w_img-tw-10))
            for k in (0, 1, 2, 3, -1, -2, -3, -4, -5):
                ty = anchor_y - 3 - k*line
                r = _tag_rect(x1, ty, tw, th)
                if r[1] < 0 or r[3] >= h_img:
                    continue
                if not any(_overlap(r, p) for p in placed):
                    chosen = (x1, ty, r)
                    break
            if chosen is not None:
                break
        if chosen is None:
            x1 = max(0, min(anchor_x, w_img-tw-10))
            ty = max(th+6, min(anchor_y+th+6, h_img-4))
            chosen = (x1, ty, _tag_rect(x1, ty, tw, th))
        x1, ty, r = chosen
        if abs(ty-(anchor_y-3)) > line/2 or abs(x1-anchor_x) > 10:
            cv2.line(frame, (anchor_x, max(0, anchor_y)),
                     (max(r[0], min(anchor_x, r[2])), max(r[1], min(anchor_y, r[3]))), color, 1)
        cv2.rectangle(frame, (r[0], r[1]), (r[2], r[3]), color, -1 if filled else 1)
        cv2.putText(frame, text, (x1+4, ty-2), FONT, scale,
                    (255, 255, 255) if filled else color, 1, cv2.LINE_AA)
        placed.append(r)


def draw_hud(frame, lines, origin=(10, 10), scale=0.62, line_h=26, pad=10, alpha=0.55):
    """左上角的半透明信息面板（Current Persons / IN / OUT / FPS）。

    lines: [(文本, 颜色), ...]，颜色是 BGR。
    """
    if not lines:
        return (origin[0], origin[1], origin[0], origin[1])
    sizes = [cv2.getTextSize(t, FONT, scale, 2)[0] for t, _ in lines]
    w = max(s[0] for s in sizes) + 2 * pad
    h = line_h * len(lines) + pad
    x, y = origin
    roi = frame[y:y + h, x:x + w]
    if roi.size:                      # 深色半透明底，保证任何背景上都看得清
        panel = roi.copy()
        cv2.rectangle(panel, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(panel, alpha, roi, 1 - alpha, 0, roi)
    for i, (t, c) in enumerate(lines):
        put_text(frame, t, (x + pad, y + pad + line_h * i + 16), c, scale)
    return (x, y, x + w, y + h)          # 返回面板矩形，供 place_tags 避开


class Stats:
    """记录每帧算法处理时间：不包含读帧、绘图、编码写盘和播放等待。"""

    def __init__(self, method):
        self.method = method
        self.rows = []
        self.t0 = None
        self.fps = 0.0        # 平滑后的实时帧率，用来在画面上显示 FPS

    def tic(self):
        self.t0 = time.perf_counter()

    def toc(self, frame_idx, count):
        dt = time.perf_counter() - self.t0
        self.rows.append((frame_idx, count, dt))
        inst = 1.0 / dt if dt > 0 else 0.0
        self.fps = inst if self.fps == 0 else 0.8 * self.fps + 0.2 * inst   # 指数平滑，避免数字乱跳
        return dt

    def save(self):
        path = os.path.join(OUT, "stats.csv")
        with open(path, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["frame", "count", "seconds"])
            wr.writerows(self.rows)
        if self.rows:
            avg = sum(r[2] for r in self.rows) / len(self.rows)
            mean_cnt = sum(r[1] for r in self.rows) / len(self.rows)
            print(f"[{self.method}] 帧数={len(self.rows)}  平均人数={mean_cnt:.2f}  "
                  f"算法平均耗时={avg*1000:.1f}ms  Processing FPS={1/avg:.1f}  -> {path}", flush=True)
        else:
            print(f"[{self.method}] 未处理任何帧", flush=True)


# ===== 2. 行人外观和遮挡关联 =====

class PersonDetector:
    """整图检测后，放大右上远景补出缩小到十余像素的行人。"""

    def __init__(self, model, device="cpu"):
        self.model = model
        self.device = device

    def predict(self, image):
        primary = self.model.predict(image, classes=[0], conf=.1, iou=.5, imgsz=640,
                                     device=self.device, verbose=False)[0].boxes.cpu().numpy()
        h, w = image.shape[:2]
        tile_w, tile_h = round(w / 3), round(h / 3)
        left = w - tile_w
        crop = image[:tile_h, left:]
        result = self.model.predict(crop, classes=[0], conf=.15, iou=.5,
                                    imgsz=640, device=self.device, verbose=False)[0]
        extra = []
        for row in result.boxes.data.cpu().numpy():
            x1, y1, x2, y2, score, cls = row
            if not (4 <= x2 - x1 and 12 <= y2 - y1 <= h * .12):
                continue
            if y2 >= tile_h - 2 or x1 < 2:
                continue  # 被裁切的小框留给整图检测。
            row = row.copy()
            row[[0, 2]] += left
            extra.append(row)
        rows = self.merge(primary.data, extra)
        return Boxes(rows, (h, w)).numpy()

    @staticmethod
    def merge(primary, extra):
        """保留整图结果；补充框去除重叠和头部/全身重复检测。"""
        kept = [r.copy() for r in np.asarray(primary).reshape(-1, 6)]
        # 同一小行人的头部框和全身框同时存在时，优先保留完整身体。
        ordered = sorted(extra, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]), reverse=True)
        for row in ordered:
            duplicate = False
            area = max(1., (row[2] - row[0]) * (row[3] - row[1]))
            for old in kept:
                intersection = float(np.prod(np.maximum(
                    0, np.minimum(row[2:4], old[2:4]) - np.maximum(row[:2], old[:2]))))
                old_area = max(1., (old[2] - old[0]) * (old[3] - old[1]))
                if (intersection / min(area, old_area) > .65
                        or intersection / (area + old_area - intersection) > .35):
                    duplicate = True
                    break
            if not duplicate:
                kept.append(row.copy())
        return np.asarray(kept, np.float32).reshape(-1, 6)


class PersonEncoder:
    """OSNet 行人外观特征。固定批次模型补零，结果逐人 L2 归一化。"""

    def __init__(self, path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"缺少行人外观模型: {path}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        info = self.session.get_inputs()[0]
        if info.shape != [16, 3, 256, 128]:
            raise ValueError(f"ReID 模型输入不兼容: {info.shape}")
        self.input_name = info.name
        self.batch_size = 16

    def __call__(self, image, boxes):
        if len(boxes) == 0:
            return np.empty((0, 512), np.float32)
        h, w = image.shape[:2]
        crops = []
        for box in boxes:
            x1, y1, x2, y2 = np.asarray(box).round().astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                crop = np.zeros((256, 128, 3), np.uint8)
            rgb = cv2.cvtColor(cv2.resize(crop, (128, 256)), cv2.COLOR_BGR2RGB)
            rgb = rgb.astype(np.float32) / 255
            normalized = (rgb - [.485, .456, .406]) / [.229, .224, .225]
            crops.append(normalized.transpose(2, 0, 1))
        features = []
        for start in range(0, len(crops), self.batch_size):
            current = crops[start:start+self.batch_size]
            blob = np.zeros((self.batch_size, 3, 256, 128), np.float32)
            blob[:len(current)] = current
            features.extend(self.session.run(None, {self.input_name: blob})[0][:len(current)])
        features = np.asarray(features, np.float32)
        return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)


def clothing_signature(image, boxes):
    """上半身 / 下半身的 HSV 颜色直方图，作为“把这个人穿的衣服记下来”的显式特征。"""
    h, w = image.shape[:2]
    result = np.zeros((len(boxes), 192), np.float32)
    for i, box in enumerate(np.asarray(boxes, np.float32).reshape(-1, 4)):
        x1, y1, x2, y2 = box.round().astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        height = y2 - y1
        if x2 - x1 < 6 or height < 12:
            continue
        for part, (a, b) in enumerate(((.06, .52), (.52, .99))):
            segment = image[y1+int(height*a):y1+int(height*b), x1:x2]
            if segment.size == 0:
                continue
            hsv = cv2.cvtColor(segment, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [24, 8], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            result[i, part*96:(part+1)*96] = hist.flatten()[:96]
        norm = np.linalg.norm(result[i])
        if norm > 1e-9:
            result[i] /= norm
    return result


class AppearanceTrack(BOTrack):
    """保留多帧外观库、衣服颜色和清晰时人体高度，避免噪声污染参考。"""

    def __init__(self, *args, **kwargs):
        clothing = kwargs.pop("clothing", None)
        self.motion_reset_frames = kwargs.pop("motion_reset_frames", 12)
        self.gallery = deque(maxlen=30)
        self.reliable = True
        self.reference_height = None
        self.clothing = None
        super().__init__(*args, **kwargs)
        self.reference_height = float(self.tlwh[3])
        self.observed_box = self.xyxy.copy()  # 最后实际观测，与出画后的外推位置分开保存。
        if clothing is not None and np.linalg.norm(clothing) > 0:
            self.clothing = np.asarray(clothing, np.float32)

    def update_features(self, feature):
        if not self.reliable:
            return
        super().update_features(feature)
        if self.curr_feat is not None:
            self.gallery.append(self.curr_feat.copy())

    def update(self, detection, frame_id):
        previous = self.reliable
        height = self.reference_height or self.tlwh[3]
        self.reliable = detection.reliable and detection.tlwh[3] > height * .75
        if self.reliable:
            self.reference_height = .9 * height + .1 * detection.tlwh[3]
        super().update(detection, frame_id)
        self.observed_box = detection.xyxy.copy()
        if self.reliable and detection.clothing is not None:
            self.clothing = detection.clothing.copy()
        self.reliable = previous

    def re_activate(self, detection, frame_id, new_id=False):
        previous = self.reliable
        height = self.reference_height or self.tlwh[3]
        self.reliable = detection.reliable and detection.tlwh[3] > height * .75
        if frame_id - self.end_frame > self.motion_reset_frames:
            # 出画后可能转向；用返回时的真实框重建运动状态，清掉旧速度。
            self.mean, self.covariance = self.kalman_filter.initiate(
                self.convert_coords(detection.tlwh)
            )
        super().re_activate(detection, frame_id, new_id)
        self.observed_box = detection.xyxy.copy()
        if self.reliable and detection.clothing is not None:
            self.clothing = detection.clothing.copy()
        self.reliable = previous


class AppearanceTracker(BOTSORT):
    """基于 BoT-SORT 的运动/外观联合关联；坐标与阈值都不绑定电线杆。

    使用基础库的卡尔曼预测、全局一对一匹配、低分框第二轮关联和轨迹生命周期。
    在第一轮/重激活时加外观距离、尺度与空间门控。仅返回当前检测支持的轨迹，
    丢失期间不会把预测框当作已检测行人绘制或计数。
    """

    def __init__(self, fps=10, appearance_limit=.45, spatial_limit=1.5,
                 long_gap_appearance=.36, clothing_limit=.50, long_gap_frames=None,
                 boundary_appearance=.33, reentry_seconds=20,
                 reentry_appearance=.42, reentry_spatial_limit=2.5):
        args = SimpleNamespace(
            track_high_thresh=.35, track_low_thresh=.1, new_track_thresh=.5,
            track_buffer=max(1, round(fps * 8)), match_thresh=.8, fuse_score=False,
            gmc_method="none", proximity_thresh=0.0, appearance_thresh=.7,
            with_reid=True, model="auto"
        )
        super().__init__(args)
        self.appearance_limit = appearance_limit
        self.spatial_limit = spatial_limit
        self.long_gap_appearance = long_gap_appearance
        self.clothing_limit = clothing_limit
        self.boundary_appearance = boundary_appearance
        self.reentry_buffer_frames = max(self.max_frames_lost, round(fps * reentry_seconds))
        self.reentry_appearance = reentry_appearance
        self.reentry_spatial_limit = reentry_spatial_limit
        self.long_gap_frames = long_gap_frames if long_gap_frames is not None else max(10, round(fps*1.2))
        self.image_shape = None
        self._provisional_id = 0

    def update(self, results, img=None, feats=None, clothing=None, **kwargs):
        """沿用基础关联步骤；去重同时核对外观，不能按位置删掉另一个人。

        img 为当前帧图像时现场计算衣服颜色；离线验证可直接传 clothing。
        """
        self.frame_id += 1
        self.image_shape = results.orig_shape
        if clothing is None and img is not None:
            clothing = clothing_signature(img, results.xyxy)
        activated, refound, lost, removed = [], [], [], []
        # 先过期再匹配，避免超时的身份在这一帧被重新激活。
        self._remove_stale_lost(removed)
        self.lost_stracks = [t for t in self.lost_stracks if t.state == TrackState.Lost]
        high, low, high_mask, low_mask = self._split_detections(results)
        detections = self.init_track(high, self._input_for(img, feats, high_mask),
                                    clothing=(clothing[high_mask] if clothing is not None else None))
        second = self.init_track(low, self._input_for(img, feats, low_mask),
                                clothing=(clothing[low_mask] if clothing is not None else None))
        for tracks, mask in ((detections, high_mask), (second, low_mask)):
            for track, index in zip(tracks, np.flatnonzero(mask)):
                track.idx = index
                track.next_id = self._next_track_id
        unconfirmed, tracked = self._split_tracked()
        pool = joint_stracks(tracked, self.lost_stracks)
        self.multi_predict(pool)
        unmatched_tracks, unmatched_detections = self._first_association(pool, detections, activated, refound)
        self._second_association(pool, unmatched_tracks, second, activated, refound, lost)
        unmatched_detections, detections = self._unconfirmed_association(
            unconfirmed, unmatched_detections, detections, activated, removed
        )
        self._init_new_tracks(unmatched_detections, detections, activated, refound)
        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
        self.tracked_stracks = joint_stracks(self.tracked_stracks, activated)
        self.tracked_stracks = joint_stracks(self.tracked_stracks, refound)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost)
        self.removed_stracks.extend(removed)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.removed_stracks)
        # 旧默认只看 IoU，会把占据旧位置的另一个新行人删掉。现在外观也必须相符。
        overlap = matching.iou_distance(self.tracked_stracks, self.lost_stracks)
        appearance = matching.embedding_distance(self.tracked_stracks, self.lost_stracks)
        drop_active, drop_lost = set(), set()
        for i, j in zip(*np.where((overlap < .15) & (appearance < .25))):
            active, missing = self.tracked_stracks[i], self.lost_stracks[j]
            if active.frame_id-active.start_frame > missing.frame_id-missing.start_frame:
                drop_lost.add(j)
            else:
                drop_active.add(i)
        self.tracked_stracks = [t for i, t in enumerate(self.tracked_stracks) if i not in drop_active]
        self.lost_stracks = [t for i, t in enumerate(self.lost_stracks) if i not in drop_lost]
        self.removed_stracks_frame = removed
        self.removed_stracks = self.removed_stracks[-1000:]
        return self._format_output()

    def _unconfirmed_association(self, unconfirmed, u_detection, detections, activated, removed):
        start = len(activated)
        result = super()._unconfirmed_association(
            unconfirmed, u_detection, detections, activated, removed
        )
        for track in activated[start:]:
            if track.track_id < 0:
                track.track_id = self._ids.__next__()
        return result

    def _next_track_id(self):
        if self.frame_id == 1:
            return self._ids.__next__()
        self._provisional_id -= 1
        return self._provisional_id

    def init_track(self, results, img=None, clothing=None):
        """img 传入的是外观特征切片；clothing 是对应的衣服颜色特征。"""
        if len(results) == 0:
            return []
        boxes = parse_bboxes(results)
        features = img if img is not None else [None] * len(results)
        clothes = clothing if clothing is not None else [None] * len(results)
        tracks = [AppearanceTrack(box, score, cls, feat, clothing=cloth,
                                  motion_reset_frames=self.long_gap_frames)
                  for box, score, cls, feat, cloth in zip(boxes, results.conf, results.cls, features, clothes)]
        for track in tracks:
            track.reliable = track.score >= .6 and track.tlwh[3] / max(track.tlwh[2], 1) > 1.6
            if any(other is not track and matching.iou_distance([track], [other])[0, 0] < .8
                   for other in tracks):
                track.reliable = False
        return tracks

    @staticmethod
    def clothing_similarity(track, detection):
        """衣服颜色余弦相似度；任一缺失返回 None（该证据不可用）。"""
        if track.clothing is None or detection.clothing is None:
            return None
        if np.linalg.norm(track.clothing) < 1e-9 or np.linalg.norm(detection.clothing) < 1e-9:
            return None
        return float(track.clothing @ detection.clothing)

    def boundary_sides(self, box, margin_scale=1):
        """框是否接触左、右、上、下边界；不绑定具体场景坐标。"""
        h, w = self.image_shape
        margin = max(12, min(h, w) * .025) * margin_scale
        return (box[0] <= margin, box[2] >= w - margin,
                box[1] <= margin, box[3] >= h - margin)

    def _remove_stale_lost(self, removed):
        """普通丢失保留 8 秒；带外观和衣服证据的边界离场另存至 20 秒。"""
        for track in self.lost_stracks:
            boundary_memory = (self.image_shape is not None and track.gallery
                               and track.clothing is not None
                               and any(self.boundary_sides(track.observed_box)))
            limit = self.reentry_buffer_frames if boundary_memory else self.max_frames_lost
            if self.frame_id - track.end_frame > limit:
                track.mark_removed()
                removed.append(track)

    def boundary_reentry_cost(self, track, detection, appearance, gap,
                             appearance_limit=None):
        """返回 None 表示非边界返回；返回 1 表示边界候选被拒绝。"""
        if (self.image_shape is None or track.state != TrackState.Lost
                or gap <= self.long_gap_frames):
            return None
        old, new = track.observed_box, detection.xyxy
        sides = zip(self.boundary_sides(old), self.boundary_sides(new, margin_scale=3))
        if not any(a and b for a, b in sides):
            return None
        reference_height = max(20, track.reference_height or old[3]-old[1])
        new_height = max(1, new[3]-new[1])
        foot_old = np.array([(old[0]+old[2])/2, old[3]])
        foot_new = np.array([(new[0]+new[2])/2, new[3]])
        distance = float(np.linalg.norm(foot_new-foot_old))/max(reference_height, new_height)
        extended = gap > self.max_frames_lost
        limit = self.reentry_appearance if extended else self.boundary_appearance
        if appearance_limit is not None:
            limit = appearance_limit
        spatial_limit = self.reentry_spatial_limit if extended else 1.5
        if appearance > limit or distance > spatial_limit or not .55 < new_height/reference_height < 1.8:
            return 1.0
        color = self.clothing_similarity(track, detection)
        if extended and color is None:
            return 1.0  # 8 秒以外只接受同时具有深度外观和衣服颜色的边界返回。
        if color is not None and color < self.clothing_limit:
            return 1.0
        return (.75*min(appearance/.5, 1) + .2*min(distance/spatial_limit, 1)
                + .05*abs(np.log(new_height/reference_height)))

    def get_dists(self, tracks, detections):
        iou_cost = matching.iou_distance(tracks, detections)
        if iou_cost.size == 0:
            return iou_cost
        appearance = matching.embedding_distance(tracks, detections)
        for i, track in enumerate(tracks):
            if track.gallery:
                gallery = np.asarray(track.gallery)
                for j, detection in enumerate(detections):
                    if detection.curr_feat is not None:
                        distances = np.sort(1 - gallery @ detection.curr_feat)
                        appearance[i, j] = min(appearance[i, j], float(np.median(distances[:3])))
        # 代价 1 高于可接受上限，代表不允许关联。
        costs = np.ones_like(iou_cost)
        for i, track in enumerate(tracks):
            box = track.xyxy
            height = max(20, track.reference_height or box[3]-box[1])
            foot = np.array([(box[0]+box[2])/2, box[3]])
            gap = max(1, self.frame_id-track.end_frame)
            for j, detection in enumerate(detections):
                target = detection.xyxy
                target_height = max(1, target[3]-target[1])
                target_foot = np.array([(target[0]+target[2])/2, target[3]])
                # 离开边界再返回时，不能继续使用向画外无限外推的位置。
                # 仅对同一边界的丢失轨迹比较最后真实位置，并提高外观权重；
                # 不允许活动轨迹通过该规则跳到边界另一人身上。
                reentry = self.boundary_reentry_cost(track, detection, appearance[i, j], gap)
                if reentry is not None:
                    costs[i, j] = reentry
                    continue
                if gap > self.max_frames_lost:
                    continue  # 延长保存的离场身份只允许同一边界返回。
                distance = float(np.linalg.norm(target_foot-foot)) / max(height, target_height)
                if (distance > min(self.spatial_limit, .7+gap*.1)
                        or target_height/height < .45 or target_height/height > 2.0):
                    continue
                reliable = detection.reliable and target_height/height > .75
                limit = self.appearance_limit if gap > 1 else self.appearance_limit+.1
                # 超过约 1 秒的缺失属于遮挡后重新出现：
                # 1) 位置要拿“最后一次真实观测”比，而不是被卡尔曼推远的预测框；
                # 2) 必须同时通过深度外观和衣服颜色两关。
                if gap > self.long_gap_frames:
                    if appearance[i, j] > self.long_gap_appearance:
                        continue
                    color = self.clothing_similarity(track, detection)
                    if color is not None and color < self.clothing_limit:
                        continue
                    old = track.observed_box
                    old_foot = np.array([(old[0]+old[2])/2, old[3]])
                    long_distance = float(np.linalg.norm(target_foot-old_foot)) / max(height, target_height)
                    if long_distance > self.spatial_limit + .1*gap:
                        continue
                    color_term = 0.0 if color is None else max(0.0, 1-color)
                    costs[i, j] = (.45*min(appearance[i, j]/.4, 1)
                                   + .35*color_term + .20*min(long_distance/1.5, 1))
                    continue
                elif appearance[i, j] > limit and (reliable or iou_cost[i, j] > .5):
                    continue
                cost = (.60 * min(appearance[i, j]/.5, 1)
                        + .25 * iou_cost[i, j] + .15 * min(distance, 1))
                if not reliable:
                    cost = max(cost, .4*iou_cost[i, j] + .2*min(distance, 1))
                costs[i, j] = cost
        return costs


# ===== 3. 计数和热力图 =====

class LineCounter:
    """仅计有效线段内的穿越；死区防抖、冷却防重复，允许往返再次计数。

    A→B 为向下的竖线时，正侧是左侧，负侧是右侧；IN 为左→右。
    超过 max_gap 帧未见的轨迹重新建立侧别，避免跨长时间缺失补算。
    """

    def __init__(self, a, b, deadband=5.0, cooldown=10, max_gap=5):
        self.a, self.b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        self.vector = self.b - self.a
        self.length = float(np.linalg.norm(self.vector))
        if self.length == 0:
            raise ValueError("计数线的两个端点不能相同")
        self.deadband = deadband
        self.cooldown = cooldown
        self.max_gap = max_gap
        self.states = {}
        self.last_events = {}
        self.count_in = self.count_out = 0

    def signed_distance(self, p):
        offset = np.asarray(p, dtype=float) - self.a
        return float(self.vector[0]*offset[1] - self.vector[1]*offset[0]) / self.length

    def update(self, tid, point, frame):
        p = np.asarray(point, dtype=float)
        distance = self.signed_distance(p)
        sign = 1 if distance > 0 else -1 if distance < 0 else 0
        stable = sign if abs(distance) > self.deadband else 0
        state = self.states.get(tid)
        if state is None or frame - state["frame"] > self.max_gap:
            self.states[tid] = {"frame": frame, "point": p, "distance": distance,
                                "last_sign": sign, "side": stable, "pending": None}
            return None

        # 用相邻观测的真实路径求交点，避免在死区内绕过端点被补算成越线。
        if sign and state["last_sign"] and sign != state["last_sign"]:
            if state["distance"] == 0:
                crossing = state["point"]
            else:
                fraction = state["distance"] / (state["distance"] - distance)
                crossing = state["point"] + fraction * (p-state["point"])
            along = float(np.dot(crossing-self.a, self.vector) / (self.length*self.length))
            state["pending"] = (sign, crossing.copy()) if 0 <= along <= 1 else None
        state["frame"], state["point"], state["distance"] = frame, p, distance
        if sign:
            state["last_sign"] = sign
        if not stable:
            return None
        old_side, pending = state["side"], state["pending"]
        state["side"], state["pending"] = stable, None
        if not old_side or stable == old_side or pending is None or pending[0] != stable:
            return None
        if frame - self.last_events.get(tid, -math.inf) < self.cooldown:
            return None
        crossing = pending[1]
        direction = "IN" if stable < 0 else "OUT"
        if direction == "IN":
            self.count_in += 1
        else:
            self.count_out += 1
        self.last_events[tid] = frame
        return {"frame": frame, "track_id": int(tid), "direction": direction,
                "x": float(crossing[0]), "y": float(crossing[1])}


def accumulate_heat(heat, point, radius=6):
    """圆内逐像素加 1，重复经过或停留会继续累加；安全裁剪画面边缘。"""
    x, y = map(int, point)
    h, w = heat.shape
    left, right = max(0, x-radius), min(w, x+radius+1)
    top, bottom = max(0, y-radius), min(h, y+radius+1)
    if left >= right or top >= bottom:
        return
    yy, xx = np.ogrid[top:bottom, left:right]
    heat[top:bottom, left:right] += ((xx-x)**2 + (yy-y)**2 <= radius**2)


# ===== 4. 主流程与运行入口 =====

def id_color(tid):
    rng = np.random.default_rng(tid * 7919)
    return tuple(int(c) for c in rng.integers(60, 210, 3))


def save_environment():
    environment = {"python": sys.version, "executable": sys.executable,
                   "opencv": cv2.__version__, "tracker": "BoT-SORT with OSNet and occlusion-aware association",
                   "timing_scope": "Detector + ReID + association + counting + heat; excludes drawing and video IO"}
    for name in ("numpy", "torch", "ultralytics", "lap", "onnxruntime"):
        environment[name] = importlib.metadata.version(name)
    with open(os.path.join(OUT, "runtime_environment.json"), "w", encoding="utf-8") as f:
        json.dump(environment, f, indent=2)


def main(show=False):
    os.makedirs(OUT, exist_ok=True)
    for path in (VIDEO, MODEL, REID_MODEL):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
    save_environment()
    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(MODEL)
    detector = PersonDetector(model, device)
    encoder = PersonEncoder(REID_MODEL)
    cap, fps, w, h, _ = open_video()
    tracker = AppearanceTracker(fps=fps)
    counter = LineCounter(LINE_A, LINE_B, deadband=5,
                          cooldown=max(1, round(fps)), max_gap=max(1, round(fps*.5)))
    out = None
    preview = Preview("D - Person ReID Tracking", show)
    stats = Stats("track")
    trails = defaultdict(list)
    last_seen = {}
    all_ids = set()
    events, track_rows = [], []
    heat = np.zeros((h, w), np.float32)
    background = None
    idx = 0
    completed = True
    try:
        out = make_writer("result.mp4", fps, w, h)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if background is None:
                background = frame.copy()
            stats.tic()
            detections = detector.predict(frame)
            features = encoder(frame, detections.xyxy)
            tracks = tracker.update(detections, img=frame, feats=features)
            annotations = []
            for row in tracks:
                x1, y1, x2, y2, raw_id, confidence, _, _ = row
                tid = int(raw_id)
                box = (x1, y1, x2, y2)
                track_rows.append({"frame": idx, "track_id": tid,
                                   "x1": float(x1), "y1": float(y1),
                                   "x2": float(x2), "y2": float(y2),
                                   "confidence": float(confidence)})
                all_ids.add(tid)
                foot = (max(0, min(w-1, int((x1+x2)/2))), max(0, min(h-1, int(y2))))
                if idx-last_seen.get(tid, idx) > counter.max_gap:
                    trails[tid].clear()
                last_seen[tid] = idx
                trails[tid].append(foot)
                trails[tid] = trails[tid][-TRAIL_LEN:]
                accumulate_heat(heat, foot)
                event = counter.update(tid, foot, idx)
                if event:
                    event["time_seconds"] = round(idx/fps, 3)
                    events.append(event)
                annotations.append((box, f"ID:{tid} Person {confidence:.2f}", id_color(tid), tid))
            stats.toc(idx, len(annotations))

            for box, _, color, tid in annotations:
                draw_boxes(frame, [box], color)
                cv2.polylines(frame, [np.asarray(trails[tid], np.int32)], False, color, 2)
            line_color = (0, 255, 255)
            cv2.line(frame, LINE_A, LINE_B, line_color, 2, cv2.LINE_AA)
            put_text(frame, "IN ->  <- OUT", (LINE_A[0]+8, LINE_A[1]-10), line_color, .45, 1)
            # 固定线标签也列入排版避让，避免被行人标签盖住。
            line_label = (LINE_B[0]+8, LINE_B[1]+20)
            put_text(frame, "Counting Line", line_label, line_color, .5, 1)
            label_w, label_h = cv2.getTextSize("Counting Line", FONT, .5, 1)[0]
            line_rect = (line_label[0], line_label[1]-label_h-3,
                         line_label[0]+label_w+3, line_label[1]+4)
            hud = draw_hud(frame, [(f"Current Persons: {len(annotations)}", (255, 255, 255)),
                                  (f"IN: {counter.count_in}  OUT: {counter.count_out}", line_color),
                                  (f"Processing FPS: {stats.fps:.1f}", line_color),
                                  (f"Total track IDs: {len(all_ids)}", (200, 255, 200))])
            place_tags(frame, [(b, text, color) for b, text, color, _ in annotations], avoid=[hud, line_rect])
            out.write(frame)
            idx += 1
            if idx % 100 == 0:
                print(f"Processed {idx} frames; active persons={len(annotations)}", flush=True)
            if not preview.show(frame):
                completed = False
                break
    finally:
        cap.release()
        if out is not None:
            out.release()
        preview.close()
    stats.save()

    if background is not None:
        np.save(os.path.join(OUT, "heat_accumulation.npy"), heat)
        smooth = cv2.GaussianBlur(heat, (0, 0), 15)
        normalized = cv2.normalize(smooth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        color = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
        overlay = np.where((normalized > 10)[..., None],
                           cv2.addWeighted(background, .45, color, .55, 0), background)
        if not cv2.imwrite(os.path.join(OUT, "heatmap.jpg"), overlay):
            raise RuntimeError("热力图保存失败")
    for name, rows, fields in (
        ("count_events.csv", events, ["frame", "time_seconds", "track_id", "direction", "x", "y"]),
        ("tracks.csv", track_rows, ["frame", "track_id", "x1", "y1", "x2", "y2", "confidence"])
    ):
        with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    summary = {"frames": idx, "completed": completed, "source_fps": fps,
               "revision": "reid-small-person-v6",
               "detector": "YOLO11s full frame + one top-right detail crop at 640",
               "tentative_ids_consume_numbers": False,
               "tracker": "AppearanceTracker (BoT-SORT + OSNet MSMT17)",
               "track_buffer_frames": tracker.max_frames_lost,
               "boundary_memory_frames": tracker.reentry_buffer_frames,
               "boundary_memory_appearance": tracker.reentry_appearance,
               "boundary_memory_spatial_limit": tracker.reentry_spatial_limit,
               "clothing_limit": tracker.clothing_limit,
               "appearance_limit": tracker.appearance_limit, "spatial_limit": tracker.spatial_limit,
               "line_a": LINE_A, "line_b": LINE_B, "deadband_pixels": counter.deadband,
               "cooldown_frames": counter.cooldown, "max_gap_frames": counter.max_gap,
               "in_left_to_right": counter.count_in, "out_right_to_left": counter.count_out,
               "total_track_ids": len(all_ids), "heat_max": float(heat.max()),
               "note": "Track IDs are not verified unique people. No detections means no drawing or counting. Human review still needed."}
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[track] IN(左->右)={counter.count_in} OUT(右->左)={counter.count_out} "
          f"累计轨迹 ID={len(all_ids)}", flush=True)
    return completed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true", help="显示连续播放窗口，Q/Esc 停止")
    args = parser.parse_args()
    main(show=args.show)
