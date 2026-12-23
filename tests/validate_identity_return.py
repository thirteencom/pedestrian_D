"""核对真实输出中的 5/6 号跨离场身份，并生成修复前后对照。"""
from pathlib import Path
import csv
import json
import shutil
import cv2
import numpy as np
from validate_output import load_tracks, match_id

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output'


def main():
    previous = OUT / 'identity_return/before_fix'
    before = load_tracks(previous / 'tracks.csv')
    after = load_tracks(OUT / 'tracks.csv')
    refs = json.loads((ROOT / 'tests/fixtures/multiple_occlusions.json').read_text())['groups']
    groups = {}
    for name in ('early_blonde_coat', 'late_red_navy', 'late_red_top'):
        points = refs[name]
        old_ids = [match_id(before, p) for p in points]
        ids = [match_id(after, p) for p in points]
        assert None not in ids and len(set(ids)) == 1, (name, ids)
        groups[name] = {'frames': [p['frame'] for p in points],
                        'before_ids': old_ids, 'after_ids': ids}
    assert groups['early_blonde_coat']['after_ids'][0] == 5
    assert groups['late_red_navy']['after_ids'][0] == 4
    assert groups['late_red_top']['after_ids'][0] not in (5, 6)
    # 对整段真实输出和固定输入重放逐帧核对，防止主流程漏传颜色证据。
    import sys
    sys.path.insert(0, str(ROOT))
    from main import AppearanceTracker
    from ultralytics.engine.results import Boxes
    tracker = AppearanceTracker()
    with np.load(ROOT / 'tests/fixtures/video_detections.npz') as detections, \
            np.load(ROOT / 'tests/fixtures/person_features.npz') as features, \
            np.load(ROOT / 'tests/fixtures/person_clothing.npz') as clothing:
        for frame_idx in range(690):
            expected = tracker.update(Boxes(detections[str(frame_idx)], (576, 768)),
                                      feats=features[str(frame_idx)], clothing=clothing[str(frame_idx)])
            actual = after[frame_idx]
            assert sorted(int(t[4]) for t in expected) == sorted(int(r['track_id']) for r in actual), frame_idx
            for t in expected:
                r = next(r for r in actual if int(r['track_id']) == int(t[4]))
                np.testing.assert_allclose(t[:4], [float(r[k]) for k in ('x1', 'y1', 'x2', 'y2')], atol=1e-3)

    old_cap = cv2.VideoCapture(str(previous / 'result.mp4'))
    new_cap = cv2.VideoCapture(str(OUT / 'result.mp4'))
    assert old_cap.isOpened() and new_cap.isOpened()
    size = (1200, 490)
    writer = cv2.VideoWriter(str(OUT / 'identity_return_review.mp4'),
                             cv2.VideoWriter_fourcc(*'mp4v'), 10, size)
    assert writer.isOpened()

    def panel(frame, title, idx):
        canvas = np.full((490, 600, 3), 24, np.uint8)
        canvas[40:] = cv2.resize(frame, (600, 450))
        cv2.putText(canvas, f'{title} | {idx / 10:.1f}s', (10, 27), 0, .65, (255, 255, 255), 2)
        return canvas

    written = 0
    for start, stop in ((300, 380), (500, 570), (640, 680), (745, 795)):
        old_cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        new_cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for idx in range(start, stop):
            ok1, old = old_cap.read()
            ok2, new = new_cap.read()
            assert ok1 and ok2
            writer.write(np.hstack((panel(old, 'BEFORE', idx), panel(new, 'FIXED: same people, stable IDs', idx))))
            written += 1
    writer.release()
    montage = []
    for idx in (300, 550, 650, 790):
        old_cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        new_cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok1, old = old_cap.read()
        ok2, new = new_cap.read()
        assert ok1 and ok2
        montage.append(np.hstack((panel(old, 'BEFORE', idx), panel(new, 'FIXED: same people, stable IDs', idx))))
    assert cv2.imwrite(str(OUT / 'identity_return_review.jpg'), np.vstack(montage))
    old_cap.release()
    new_cap.release()
    cap = cv2.VideoCapture(str(OUT / 'identity_return_review.mp4'))
    decoded = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        assert frame.shape == (490, 1200, 3)
        decoded += 1
    cap.release()
    assert decoded == written == 240
    shutil.copy2(OUT / 'result.mp4', OUT / 'result_identity_v6.mp4')
    shutil.copy2(OUT / 'identity_return/full_run.log', OUT / 'run_log.txt')
    report = json.loads((OUT / 'validation.json').read_text())
    report['boundary_return_references'] = groups
    report['live_output_matches_fixture_replay'] = True
    report['identity_review_frames'] = decoded
    (OUT / 'validation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'status': 'passed', 'groups': groups, 'comparison_frames': decoded}, indent=2))


if __name__ == '__main__':
    main()
