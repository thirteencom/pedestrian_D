"""整段视频稀疏参考点的身份关联回归；不是完整人工跟踪真值。"""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from main import AppearanceTracker, PersonDetector, PersonEncoder, REID_MODEL, VIDEO
import cv2

ROOT = Path(__file__).resolve().parents[1]


def iou(a, b):
    low, high = np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])
    intersection = np.prod(np.maximum(0, high-low))
    return intersection / max(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-intersection, 1e-9)


class OcclusionRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = json.loads((ROOT/'tests/fixtures/multiple_occlusions.json').read_text())['groups']
        cls.frames = {}
        args = SimpleNamespace(track_high_thresh=.25, track_low_thresh=.1, new_track_thresh=.25,
                               track_buffer=30, match_thresh=.9, fuse_score=True)
        cls.before = {}
        tracker, previous = AppearanceTracker(), BYTETracker(args)
        cls.all_unique = True
        with np.load(ROOT/'tests/fixtures/video_detections.npz') as detections, \
                np.load(ROOT/'tests/fixtures/person_features.npz') as features, \
                np.load(ROOT/'tests/fixtures/person_clothing.npz') as clothing:
            for frame in range(795):
                boxes = Boxes(detections[str(frame)], (576, 768))
                tracks = tracker.update(boxes, feats=features[str(frame)],
                                       clothing=clothing[str(frame)])
                cls.frames[frame] = tracks.copy()
                cls.before[frame] = previous.update(boxes).copy()
                ids = [int(t[4]) for t in tracks]
                cls.all_unique &= len(ids) == len(set(ids))

    def match(self, outputs, point):
        rows = outputs[point['frame']]
        self.assertGreater(len(rows), 0)
        target = np.asarray(point['box'])
        best = max(rows, key=lambda row: iou(row[:4], target))
        self.assertGreater(iou(best[:4], target), .5)
        return int(best[4])

    def test_multiple_people_keep_identity_across_references(self):
        for name, points in self.reference.items():
            with self.subTest(person_segment=name):
                ids = [self.match(self.frames, point) for point in points]
                self.assertEqual(len(set(ids)), 1, f'{name}: {ids}')

    def test_different_people_have_different_ids(self):
        persons = {}
        for name, points in self.reference.items():
            for point in points:
                persons.setdefault(point['frame'], []).append((name, self.match(self.frames, point)))
        for frame, values in persons.items():
            with self.subTest(frame=frame):
                self.assertEqual(len({value[1] for value in values}), len(values), values)
        self.assertTrue(self.all_unique)

    def test_returning_pair_do_not_merge_with_red_top(self):
        navy = [self.match(self.frames, p) for p in self.reference['late_red_navy']]
        blonde = [self.match(self.frames, p) for p in self.reference['early_blonde_coat']]
        red_top = [self.match(self.frames, p) for p in self.reference['late_red_top']]
        self.assertEqual(len(set(navy)), 1)
        self.assertEqual(len(set(blonde)), 1)
        self.assertEqual(len(set(red_top)), 1)
        self.assertEqual(len({navy[0], blonde[0], red_top[0]}), 3)

    def test_previous_solution_fails_multiple_segments(self):
        changes = 0
        for name in ('early_black_coat', 'early_brown_blue_jeans', 'late_bald_pole'):
            ids = [self.match(self.before, point) for point in self.reference[name]]
            changes += sum(a != b for a, b in zip(ids, ids[1:]))
        self.assertGreaterEqual(changes, 3)

    def test_real_encoder_matches_saved_fixture(self):
        cap = cv2.VideoCapture(VIDEO)
        ok, frame = cap.read()
        cap.release()
        self.assertTrue(ok)
        encoder = PersonEncoder(REID_MODEL)
        with np.load(ROOT/'tests/fixtures/video_detections.npz') as detections, \
                np.load(ROOT/'tests/fixtures/person_features.npz') as features:
            actual = encoder(frame, detections['0'][:, :4])
            np.testing.assert_allclose(actual, features['0'], atol=2e-5)
            np.testing.assert_allclose(np.linalg.norm(actual, axis=1), 1, atol=1e-5)


class AssociationBoundaries(unittest.TestCase):
    @staticmethod
    def feature(index):
        feature = np.zeros(512, np.float32)
        feature[index] = 1
        return feature

    def update(self, tracker, boxes, features, clothing=None):
        data = np.asarray([list(box)+[.9, 0] for box in boxes], np.float32).reshape(-1, 6)
        features = np.asarray(features, np.float32).reshape(-1, 512)
        return tracker.update(Boxes(data, (576, 768)), feats=features, clothing=clothing)

    def test_unconfirmed_candidates_do_not_skip_permanent_ids(self):
        tracker = AppearanceTracker()
        feature = self.feature(0)
        first = self.update(tracker, [(100, 100, 130, 190)], [feature])
        self.assertEqual(int(first[0, 4]), 1)
        self.assertEqual(len(self.update(tracker, [(400, 100, 430, 190)], [self.feature(1)])), 0)
        self.assertTrue(tracker.tracked_stracks[-1].track_id < 0)
        self.assertEqual(len(self.update(tracker, [], [])), 0)
        self.assertEqual(len(self.update(tracker, [(500, 100, 530, 190)], [self.feature(2)])), 0)
        confirmed = self.update(tracker, [(502, 100, 532, 190)], [self.feature(2)])
        self.assertEqual(int(confirmed[0, 4]), 2)

    def test_brief_occlusion_recovers_same_id_without_ghost_box(self):
        tracker = AppearanceTracker()
        first = self.update(tracker, [(100, 100, 130, 190)], [self.feature(0)])
        initial_id = int(first[0, 4])
        for _ in range(5):
            self.assertEqual(len(self.update(tracker, [], [])), 0)
        recovered = self.update(tracker, [(115, 100, 145, 190)], [self.feature(0)])
        self.assertEqual(int(recovered[0, 4]), initial_id)

    def test_different_appearance_cannot_take_lost_id(self):
        tracker = AppearanceTracker()
        first = self.update(tracker, [(100, 100, 130, 190)], [self.feature(0)])
        old_id = int(first[0, 4])
        self.update(tracker, [], [])
        self.update(tracker, [(102, 100, 132, 190)], [self.feature(1)])
        result = self.update(tracker, [(104, 100, 134, 190)], [self.feature(1)])
        self.assertNotEqual(int(result[0, 4]), old_id)

    def test_same_appearance_far_away_does_not_merge(self):
        tracker = AppearanceTracker()
        first = self.update(tracker, [(100, 100, 130, 190)], [self.feature(0)])
        old_id = int(first[0, 4])
        self.update(tracker, [], [])
        self.update(tracker, [(600, 100, 630, 190)], [self.feature(0)])
        result = self.update(tracker, [(602, 100, 632, 190)], [self.feature(0)])
        self.assertNotEqual(int(result[0, 4]), old_id)

    def test_same_clothes_two_visible_people_stay_separate(self):
        tracker = AppearanceTracker()
        tracks = self.update(tracker, [(100, 100, 130, 190), (300, 100, 330, 190)],
                             [self.feature(0), self.feature(0)])
        self.assertEqual(len(tracks), 2)
        self.assertEqual(len(set(tracks[:, 4])), 2)

    def test_cropped_body_does_not_replace_reference_height(self):
        tracker = AppearanceTracker()
        self.update(tracker, [(100, 100, 130, 190)], [self.feature(0)])
        for _ in range(2):
            self.update(tracker, [(100, 150, 130, 190)], [self.feature(0)])
        track = next(t for t in tracker.tracked_stracks + tracker.lost_stracks if t.track_id == 1)
        self.assertAlmostEqual(track.reference_height, 90)

    def test_return_after_exiting_keeps_id_and_does_not_take_nearer_person(self):
        tracker = AppearanceTracker()
        first_feature, second_feature = self.feature(0), self.feature(1)
        tracks = self.update(tracker, [(690, 180, 720, 270), (690, 300, 720, 390)],
                             [first_feature, second_feature])
        first_id = int(tracks[0, 4])
        for x in (710, 730, 745):
            self.update(tracker, [(x, 180, min(x+30, 768), 270), (x, 300, min(x+30, 768), 390)],
                        [first_feature, second_feature])
        for _ in range(20):
            self.update(tracker, [], [])
        returned = self.update(tracker, [(741, 180, 768, 270)], [first_feature])
        self.assertEqual(int(returned[0, 4]), first_id)

    def test_same_appearance_opposite_boundary_cannot_reuse_id(self):
        tracker = AppearanceTracker()
        initial = self.update(tracker, [(740, 180, 768, 270)], [self.feature(0)])
        initial_id = int(initial[0, 4])
        for _ in range(10):
            self.update(tracker, [], [])
        self.update(tracker, [(0, 180, 30, 270)], [self.feature(0)])
        result = self.update(tracker, [(2, 180, 32, 270)], [self.feature(0)])
        self.assertNotEqual(int(result[0, 4]), initial_id)

    def test_active_track_cannot_use_boundary_return_rule(self):
        tracker = AppearanceTracker()
        self.update(tracker, [(740, 180, 768, 270)], [self.feature(0)])
        candidate = tracker.init_track(Boxes(np.array([[740, 180, 768, 270, .9, 0]], np.float32),
                                            (576, 768)), np.array([self.feature(0)]))[0]
        active = tracker.tracked_stracks[0]
        self.assertIsNone(tracker.boundary_reentry_cost(active, candidate, 0, 3))

    def boundary_departure(self, tracker):
        feature = self.feature(0)
        clothing = np.eye(1, 192, dtype=np.float32)
        tracks = self.update(tracker, [(735, 260, 765, 350)], [feature], clothing)
        old_id = int(tracks[0, 4])
        self.update(tracker, [(745, 260, 768, 350)], [feature], clothing)
        for _ in range(140):
            self.assertEqual(len(self.update(tracker, [], [])), 0)
        return old_id, feature, clothing

    def test_boundary_return_after_fourteen_seconds_keeps_id(self):
        tracker = AppearanceTracker()
        old_id, feature, clothing = self.boundary_departure(tracker)
        returned = self.update(tracker, [(720, 440, 768, 576)], [feature], clothing)
        self.assertEqual(int(returned[0, 4]), old_id)
        # 短暂漏检仍按正常运动关联，不能重新套用较严格的离场返回阈值。
        self.update(tracker, [], [])
        continued = self.update(tracker, [(700, 430, 748, 566)], [feature], clothing)
        self.assertEqual(int(continued[0, 4]), old_id)

    def test_extended_boundary_memory_rejects_other_clothes_or_boundary(self):
        for box, wrong_clothes in (((720, 440, 768, 576), True),
                                   ((0, 440, 48, 576), False),
                                   ((400, 260, 430, 350), False)):
            with self.subTest(box=box, wrong_clothes=wrong_clothes):
                tracker = AppearanceTracker()
                old_id, feature, clothing = self.boundary_departure(tracker)
                if wrong_clothes:
                    clothing = np.roll(clothing, 1, axis=1)
                self.update(tracker, [box], [feature], clothing)
                result = self.update(tracker, [box], [feature], clothing)
                self.assertEqual(len(result), 1)
                self.assertNotEqual(int(result[0, 4]), old_id)

    def test_tiled_person_detections_merge_without_duplicate_boxes(self):
        primary = np.array([[100, 100, 130, 190, .9, 0]], np.float32)
        tiles = np.array([[102, 101, 131, 189, .8, 0],
                          [200, 50, 212, 83, .4, 0],
                          [202, 51, 211, 70, .6, 0]], np.float32)
        merged = PersonDetector.merge(primary, tiles)
        self.assertEqual(len(merged), 2)
        np.testing.assert_array_equal(merged[0], primary[0])
        np.testing.assert_array_equal(merged[1], tiles[1])

    def test_boundary_memory_expires_before_matching(self):
        tracker = AppearanceTracker()
        old_id, feature, clothing = self.boundary_departure(tracker)
        track = next(t for t in tracker.lost_stracks if t.track_id == old_id)
        while tracker.frame_id - track.end_frame <= tracker.reentry_buffer_frames:
            self.update(tracker, [], [])
        self.update(tracker, [(740, 260, 768, 350)], [feature], clothing)
        result = self.update(tracker, [(739, 260, 767, 350)], [feature], clothing)
        self.assertNotEqual(int(result[0, 4]), old_id)

    def test_unreliable_reappearance_keeps_clean_clothing_reference(self):
        tracker = AppearanceTracker()
        old_id, feature, clothing = self.boundary_departure(tracker)
        track = next(t for t in tracker.lost_stracks if t.track_id == old_id)
        noisy = np.roll(clothing, 1, axis=1)
        box = Boxes(np.array([[720, 440, 768, 576, .9, 0]], np.float32), (576, 768))
        candidate = tracker.init_track(box, np.array([feature]), clothing=noisy)[0]
        candidate.reliable = False
        track.re_activate(candidate, tracker.frame_id + 1)
        np.testing.assert_array_equal(track.clothing, clothing[0])
        np.testing.assert_allclose(track.mean[4:], 0, atol=1e-6)
        np.testing.assert_allclose(track.xyxy, candidate.xyxy, atol=1e-4)

    def test_expired_lost_track_is_not_revived(self):
        tracker = AppearanceTracker(fps=1)
        first = self.update(tracker, [(100, 100, 130, 190)], [self.feature(0)])
        old_id = int(first[0, 4])
        for _ in range(12):
            self.update(tracker, [], [])
        self.update(tracker, [(100, 100, 130, 190)], [self.feature(0)])
        result = self.update(tracker, [(102, 100, 132, 190)], [self.feature(0)])
        self.assertNotEqual(int(result[0, 4]), old_id)


if __name__ == '__main__':
    unittest.main()
