"""生成右上方小行人及开后备箱片段的放大复核视频。"""
from pathlib import Path
import csv
import json
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output'


def main():
    by_frame = {}
    with (OUT / 'tracks.csv').open(encoding='utf-8') as f:
        for row in csv.DictReader(f):
            frame = int(row['frame'])
            if frame >= 690 and float(row['x1']) >= 700 and float(row['y1']) <= 120:
                by_frame.setdefault(frame, []).append(row)
    expected = {}
    for frame in (722, 736, 750, 794):
        rows = by_frame.get(frame, [])
        assert rows, f'no small-person track at frame {frame}'
        expected[frame] = sorted({int(r['track_id']) for r in rows})
    assert len(set(expected[722] + expected[736] + expected[750] + expected[794])) == 1, expected

    cap = cv2.VideoCapture(str(ROOT / 'data/samples_data_vtest.avi'))
    assert cap.isOpened()
    size = (800, 480)
    writer = cv2.VideoWriter(str(OUT / 'small_person_review.mp4'),
                             cv2.VideoWriter_fourcc(*'mp4v'), 10, size)
    assert writer.isOpened()
    montage = []
    for frame_idx in range(700, 795):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        assert ok
        crop = frame[:192, 512:768].copy()
        for row in by_frame.get(frame_idx, []):
            x1, y1, x2, y2 = [round(float(row[k])) for k in ('x1', 'y1', 'x2', 'y2')]
            cv2.rectangle(crop, (max(0, x1 - 512), max(0, y1)),
                          (min(255, x2 - 512), min(191, y2)), (0, 255, 0), 1)
            cv2.putText(crop, f'ID:{row["track_id"]}',
                        (max(0, x1 - 512 - 28), max(14, y1 - 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, .35, (0, 255, 0), 1)
        enlarged = cv2.resize(crop, (544, 408), interpolation=cv2.INTER_CUBIC)
        scene = cv2.resize(frame, (256, 192))
        canvas = np.zeros((480, 800, 3), np.uint8)
        canvas[:192, :256] = scene
        canvas[:408, 256:] = enlarged
        cv2.putText(canvas, f'{frame_idx / 10:.1f}s', (8, 215), 0, .7, (255, 255, 255), 1)
        writer.write(canvas)
        if frame_idx in (700, 736, 750, 770, 785, 794):
            still = canvas.copy()
            cv2.putText(still, f'{frame_idx / 10:.1f}s', (8, 215), 0, .7, (0, 255, 255), 2)
            montage.append(still)
    cap.release()
    writer.release()
    assert cv2.imwrite(str(OUT / 'small_person_review.jpg'), np.vstack(montage))
    cap = cv2.VideoCapture(str(OUT / 'small_person_review.mp4'))
    decoded = 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        assert image.shape == (480, 800, 3)
        decoded += 1
    cap.release()
    assert decoded == 95
    report = {'status': 'passed', 'identity_by_frame': expected,
              'review_frames': decoded, 'confirmed_start_frame': 722}
    (OUT / 'small_person_validation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
