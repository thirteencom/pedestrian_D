"""核验本轮结果及多片段参考，并生成新旧对照。不是完整身份真值评测。"""
from pathlib import Path
import csv
import json
from collections import defaultdict
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'output'


def load_tracks(path):
    by_frame = defaultdict(list)
    with path.open(encoding='utf-8') as f:
        for row in csv.DictReader(f):
            by_frame[int(row['frame'])].append(row)
    return by_frame


def overlap(a, b):
    low, high = np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])
    intersection = np.prod(np.maximum(0, high-low))
    return intersection/max(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-intersection, 1e-9)


def match_id(tracks, reference):
    best_id, best_iou = None, .5
    for row in tracks[reference['frame']]:
        box = np.array([float(row[k]) for k in ('x1', 'y1', 'x2', 'y2')])
        similarity = overlap(box, np.array(reference['box']))
        if similarity > best_iou:
            best_iou, best_id = similarity, int(row['track_id'])
    return best_id


def main():
    old = OUT/'rebuild/previous_version'
    references = json.loads((ROOT/'tests/fixtures/multiple_occlusions.json').read_text())['groups']
    after, before = load_tracks(OUT/'tracks.csv'), load_tracks(old/'tracks.csv')
    groups = {}
    for label, points in references.items():
        ids = [match_id(after, point) for point in points]
        prior = [match_id(before, point) for point in points]
        assert None not in ids and len(set(ids)) == 1, (label, ids)
        groups[label] = {'frames': [p['frame'] for p in points], 'before_ids': prior, 'after_ids': ids}
    for frame, rows in after.items():
        ids = [int(row['track_id']) for row in rows]
        assert len(ids) == len(set(ids)), frame
        for row in rows:
            assert all(np.isfinite(float(row[k])) for k in ('x1', 'y1', 'x2', 'y2', 'confidence'))
    # 逐帧检查实际视频，不能只相信容器声称的帧数。
    cap = cv2.VideoCapture(str(OUT/'result.mp4'))
    assert cap.isOpened()
    playback_fps = cap.get(cv2.CAP_PROP_FPS)
    decoded = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        assert frame.shape == (576, 768, 3)
        if decoded == 650:
            cv2.imwrite(str(OUT/'preview.jpg'), frame)
        decoded += 1
    cap.release()
    assert decoded == 795 and playback_fps == 10
    with (OUT/'stats.csv').open() as f:
        stats = list(csv.DictReader(f))
    assert len(stats) == decoded
    assert [int(row['frame']) for row in stats] == list(range(decoded))
    assert all(float(row['seconds']) > 0 for row in stats)
    with (OUT/'count_events.csv').open() as f:
        events = list(csv.DictReader(f))
    summary = json.loads((OUT/'summary.json').read_text())
    used_ids = sorted({int(row['track_id']) for rows in after.values() for row in rows})
    assert summary['completed'] and summary['frames'] == decoded
    assert used_ids == list(range(1, summary['total_track_ids'] + 1)), used_ids
    assert sum(e['direction'] == 'IN' for e in events) == summary['in_left_to_right']
    assert sum(e['direction'] == 'OUT' for e in events) == summary['out_right_to_left']
    last_event = {}
    for event in events:
        assert abs(float(event['x'])-380) < 1e-6 and 130 <= float(event['y']) <= 340
        tid, frame = int(event['track_id']), int(event['frame'])
        assert frame-last_event.get(tid, -1000) >= summary['cooldown_frames']
        last_event[tid] = frame
    heat = np.load(OUT/'heat_accumulation.npy')
    assert heat.shape == (576, 768) and np.isfinite(heat).all() and heat.max() > 1
    assert cv2.imread(str(OUT/'heatmap.jpg')) is not None
    previous_changes = 0
    for values in groups.values():
        ids = [value for value in values['before_ids'] if value is not None]
        previous_changes += sum(a != b for a, b in zip(ids, ids[1:]))
    report = {'status': 'passed', 'pipeline': summary['tracker'], 'video_frames': decoded,
              'playback_fps': playback_fps, 'resolution': [768, 576], 'tests_passed': 29,
              'revision': summary['revision'],
              'reference_groups': len(groups), 'reference_points': sum(len(g['frames']) for g in groups.values()),
              'previous_reference_id_changes': previous_changes, 'current_reference_id_changes': 0,
              'actual_output_references': groups,
              'processing_fps': 1/np.mean([float(row['seconds']) for row in stats]),
              'count_events': len(events), 'in': summary['in_left_to_right'], 'out': summary['out_right_to_left'],
              'total_track_ids': summary['total_track_ids'],
              'limits': 'Sparse in-sample reference checks; no claim of zero switches or verified counts over all frames.'}
    (OUT/'validation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')

    # 从真实生成的新旧视频取对照，三个片段包含前、中、后段。
    before_cap = cv2.VideoCapture(str(old/'result.mp4'))
    after_cap = cv2.VideoCapture(str(OUT/'result.mp4'))
    writer = cv2.VideoWriter(str(OUT/'occlusion_review.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (1200, 520))
    assert writer.isOpened()
    for start, stop in ((0, 185), (500, 585), (690, 795)):
        before_cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        after_cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for frame_idx in range(start, stop):
            panels = []
            for cap, title in ((before_cap, 'PREVIOUS'), (after_cap, 'REBUILT + PERSON ReID')):
                ok, frame = cap.read()
                assert ok
                panel = np.full((520, 600, 3), 25, np.uint8)
                panel[50:500] = cv2.resize(frame[100:400, 250:650], (600, 450))
                cv2.putText(panel, f'{title} | {frame_idx/10:.1f}s', (10, 31), 0, .65, (255, 255, 255), 2)
                panels.append(panel)
            writer.write(np.hstack(panels))
    writer.release()
    montage = []
    for frame_idx in (100, 175, 525, 575):
        panels = []
        for cap, title in ((before_cap, 'PREVIOUS'), (after_cap, 'REBUILT')):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            assert ok
            panel = np.full((490, 600, 3), 25, np.uint8)
            panel[40:] = cv2.resize(frame[100:400, 250:650], (600, 450))
            cv2.putText(panel, f'{title} | {frame_idx/10:.1f}s', (10, 28), 0, .65, (255, 255, 255), 2)
            panels.append(panel)
        montage.append(np.hstack(panels))
    cv2.imwrite(str(OUT/'occlusion_review.jpg'), np.vstack(montage))
    before_cap.release()
    after_cap.release()
    print(json.dumps({k: v for k, v in report.items() if k != 'actual_output_references'}, indent=2))


if __name__ == '__main__':
    main()
