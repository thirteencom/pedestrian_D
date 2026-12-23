"""检查本轮实际输出里的 1/2 号出画再返回，并生成可直接播放的新旧对照。"""
import csv
import json
import shutil
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'output'


def main():
    old = OUT/'reentry/before_fix'
    refs = json.loads((ROOT/'tests/fixtures/multiple_occlusions.json').read_text())['groups']
    tracks = list(csv.DictReader((OUT/'tracks.csv').open(encoding='utf-8')))
    groups = {}
    for label, expected in (('early_black_coat', 1), ('early_dark_trousers', 2)):
        ids = []
        for reference in refs[label]:
            target = np.array(reference['box'])
            candidates = [row for row in tracks if int(row['frame']) == reference['frame']]
            def iou(row):
                box = np.array([float(row[k]) for k in ('x1','y1','x2','y2')])
                area = np.prod(np.maximum(0,np.minimum(box[2:],target[2:])-np.maximum(box[:2],target[:2])))
                return area/max(np.prod(box[2:]-box[:2])+np.prod(target[2:]-target[:2])-area,1e-9)
            best = max(candidates,key=iou)
            assert iou(best) > .5
            ids.append(int(best['track_id']))
        assert all(value == expected for value in ids), (label, ids)
        groups[label] = {'frames':[p['frame'] for p in refs[label]], 'ids':ids}
    # 使用完整真实输出视频，不重绘 ID。
    a = cv2.VideoCapture(str(old/'result.mp4'))
    b = cv2.VideoCapture(str(OUT/'result.mp4'))
    writer = cv2.VideoWriter(str(OUT/'reentry_review.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10,(1200,510))
    assert writer.isOpened()
    def panel(frame,title,idx):
        tile=np.full((510,600,3),25,np.uint8)
        tile[45:495]=cv2.resize(frame,(600,450))
        cv2.putText(tile,f'{title} | {idx/10:.1f}s',(10,30),0,.7,(255,255,255),2)
        return tile
    a.set(cv2.CAP_PROP_POS_FRAMES,100)
    b.set(cv2.CAP_PROP_POS_FRAMES,100)
    for idx in range(100,311):
        ok1,f1=a.read();ok2,f2=b.read();assert ok1 and ok2
        writer.write(np.hstack([panel(f1,'BEFORE',idx),panel(f2,'REENTRY FIX',idx)]))
    writer.release()
    montage=[]
    for idx in (125,190,225,250):
        a.set(cv2.CAP_PROP_POS_FRAMES,idx);b.set(cv2.CAP_PROP_POS_FRAMES,idx)
        ok1,f1=a.read();ok2,f2=b.read();assert ok1 and ok2
        montage.append(np.hstack([panel(f1,'BEFORE',idx),panel(f2,'REENTRY FIX',idx)]))
    cv2.imwrite(str(OUT/'reentry_review.jpg'),np.vstack(montage))
    a.release();b.release()
    # 用不同文件名区分已在播放器中打开的旧结果；以后 run.bat 仍更新 result.mp4。
    shutil.copy2(OUT/'result.mp4',OUT/'result_reentry_v2.mp4')
    validation=json.loads((OUT/'validation.json').read_text())
    validation['revision']='reid-boundary-reentry-v2'
    validation['reentry_references']=groups
    validation['reentry_clip_frames']=211
    (OUT/'validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
    print(json.dumps(groups,indent=2))


if __name__ == '__main__':
    main()
