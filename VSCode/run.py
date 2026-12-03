from __future__ import annotations
import argparse, json, time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

PERSON_ID = 5
HELMET_ID = 0
NO_HELMET_ID = 6
CONF = 0.10

def hungarian_assignment(cost):
    cost = np.asarray(cost, dtype=float)
    if cost.ndim != 2:
        raise ValueError("Cost matrix must be 2-dimensional.")
    n, m = cost.shape
    if n == 0 or m == 0:
        return [], []
    transposed = False
    if n > m:
        cost = cost.T
        n, m = cost.shape
        transposed = True
    u = np.zeros(n + 1); v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=int); way = np.zeros(m + 1, dtype=int)
    for i in range(1, n + 1):
        p[0] = i; j0 = 0
        minv = np.full(m + 1, np.inf); used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True; i0 = p[j0]
            delta = np.inf; j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0-1, j-1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur; way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]; j1 = j
            if not np.isfinite(delta):
                break
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta; v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]; p[j0] = p[j1]; j0 = j1
            if j0 == 0:
                break
    pairs = [(p[j]-1, j-1) for j in range(1, m+1) if p[j] != 0]
    if transposed:
        pairs = [(j, i) for i, j in pairs]
    return [i for i, j in pairs], [j for i, j in pairs]

def head_match_score(person_box, detection_box, confidence):
    px1, py1, px2, py2 = map(float, person_box)
    dx1, dy1, dx2, dy2 = map(float, detection_box)
    pw = max(1.0, px2-px1); ph = max(1.0, py2-py1)
    cx = (dx1+dx2)/2; cy = (dy1+dy2)/2
    if not (px1-0.08*pw <= cx <= px2+0.08*pw and
            py1-0.02*ph <= cy <= py1+0.38*ph):
        return None
    if (dx2-dx1) > 0.65*pw or (dy2-dy1) > 0.30*ph:
        return None
    target_x = (px1+px2)/2; target_y = py1+0.16*ph
    distance = np.sqrt(((cx-target_x)/pw)**2 + ((cy-target_y)/ph)**2)
    if distance > 0.34:
        return None
    return float(confidence) - 0.30*distance

def associate_global(persons, detections):
    if not persons or not detections:
        return set(), {}
    n, m = len(persons), len(detections)
    cost = np.full((n, m+n), 1e6, dtype=float)
    for i, person in enumerate(persons):
        for j, det in enumerate(detections):
            score = head_match_score(person["box"], det["box"], det["conf"])
            if score is not None:
                cost[i, j] = -score
        cost[i, m+i] = 0.0
    rows, cols = hungarian_assignment(cost)
    matches, details = set(), {}
    for i, j in zip(rows, cols):
        if j < m and cost[i, j] < 0:
            matches.add(i)
            details[i] = {"detection_index": j, "score": float(-cost[i, j])}
    return matches, details

def point_in_polygon(point, polygon):
    return cv2.pointPolygonTest(np.asarray(polygon, dtype=np.int32), point, False) >= 0

def process_video(model, src, roi_norm, out_dir, csv_dir, imgsz, device, conf):
    stem = src.stem
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open input video: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not fps or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(f"Invalid video metadata: {src}")
    polygon = np.array([[round(x*width), round(y*height)] for x,y in roi_norm], dtype=np.int32)
    out_path = out_dir / f"{stem}_safety_output_v2.mp4"
    csv_path = csv_dir / f"{stem}_events_v2.csv"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width,height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create output video: {out_path}")
    rows=[]; counts=Counter(); previous_roi={}; entered_at={}; last_seen={}
    frame_idx=0; started=time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            result = model.track(frame, persist=(frame_idx>0), tracker="bytetrack.yaml",
                                 imgsz=imgsz, conf=conf, classes=[PERSON_ID,HELMET_ID,NO_HELMET_ID],
                                 device=device, verbose=False)[0]
            persons=[]; helmets=[]; nohelmets=[]
            if result.boxes is not None and len(result.boxes):
                boxes=result.boxes.xyxy.cpu().numpy()
                classes=result.boxes.cls.cpu().numpy().astype(int)
                scores=result.boxes.conf.cpu().numpy()
                ids=(result.boxes.id.cpu().numpy().astype(int) if result.boxes.id is not None
                     else np.full(len(classes),-1))
                for box, cls_id, score, tid in zip(boxes,classes,scores,ids):
                    item={"box":box.tolist(),"conf":float(score),"track_id":int(tid)}
                    if cls_id==PERSON_ID: persons.append(item)
                    elif cls_id==HELMET_ID: helmets.append(item)
                    elif cls_id==NO_HELMET_ID: nohelmets.append(item)
            hm, hd=associate_global(persons,helmets)
            nm, nd=associate_global(persons,nohelmets)
            cv2.polylines(frame,[polygon],True,(0,165,255),3)
            timestamp=frame_idx/fps
            for pi, person in enumerate(persons):
                x1,y1,x2,y2=map(int,person["box"])
                foot=(int((x1+x2)/2),y2)
                inside=bool(point_in_polygon(foot,polygon))
                tid=person["track_id"]
                prev=previous_roi.get(tid) if tid>=0 else None
                entry=bool(tid>=0 and inside and prev is False)
                exit_event=bool(tid>=0 and not inside and prev is True)
                if tid>=0:
                    previous_roi[tid]=inside; last_seen[tid]=frame_idx
                    if entry: entered_at[tid]=timestamp
                    if exit_event: entered_at.pop(tid,None)
                duration=(timestamp-entered_at[tid] if tid>=0 and inside and tid in entered_at
                          else 0.0 if inside else None)
                has_helmet=pi in hm; explicit_nohelmet=pi in nm
                if inside:
                    status,reason,color="RED_ROI","ROI OCCUPIED",(0,0,255)
                elif explicit_nohelmet:
                    status,reason,color="RED_NO_HELMET","NO HELMET",(0,0,255)
                elif not has_helmet:
                    status,reason,color="RED_UNVERIFIED","HELMET UNVERIFIED",(0,0,255)
                else:
                    status,reason,color="GREEN_SAFE","HELMET VERIFIED",(0,200,0)
                counts[status]+=1
                cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                cv2.putText(frame,f"ID {tid} | {reason}",(max(4,x1),max(22,y1-8)),
                            cv2.FONT_HERSHEY_SIMPLEX,0.52,color,2,cv2.LINE_AA)
                cv2.circle(frame,foot,5,color,-1)
                if has_helmet:
                    hb=helmets[hd[pi]["detection_index"]]["box"]
                    ax1,ay1,ax2,ay2=map(int,hb)
                    cv2.rectangle(frame,(ax1,ay1),(ax2,ay2),(255,200,0),2)
                    cv2.line(frame,((ax1+ax2)//2,(ay1+ay2)//2),
                             (int((x1+x2)/2),int(y1+0.16*(y2-y1))),(255,200,0),1)
                rows.append({
                    "video":src.name,"frame":frame_idx,"timestamp_sec":round(timestamp,3),
                    "track_id":tid,"x1":x1,"y1":y1,"x2":x2,"y2":y2,
                    "person_conf":person["conf"],"roi_inside":inside,
                    "roi_entry_event":entry,"roi_exit_event":exit_event,
                    "duration_inside_sec":duration,"helmet_associated":has_helmet,
                    "helmet_detection_conf":(helmets[hd[pi]["detection_index"]]["conf"] if has_helmet else None),
                    "explicit_no_helmet":explicit_nohelmet,
                    "no_helmet_detection_conf":(nohelmets[nd[pi]["detection_index"]]["conf"] if explicit_nohelmet else None),
                    "status":status,"decision_reason":reason
                })
            stale=[tid for tid,last in last_seen.items() if frame_idx-last>60]
            for tid in stale:
                previous_roi.pop(tid,None); entered_at.pop(tid,None); last_seen.pop(tid,None)
            writer.write(frame)
            frame_idx+=1
    finally:
        cap.release(); writer.release()
    elapsed=time.time()-started
    pd.DataFrame(rows).to_csv(csv_path,index=False)
    if not out_path.exists() or out_path.stat().st_size < 1024:
        raise RuntimeError(f"Output video failed: {out_path}")
    return {"video":src.name,"frames_processed":frame_idx,"person_frame_decisions":len(rows),
            "green_person_frames":counts["GREEN_SAFE"],
            "red_person_frames":sum(counts[k] for k in ["RED_ROI","RED_NO_HELMET","RED_UNVERIFIED"]),
            "processing_fps":round(frame_idx/elapsed,2) if elapsed else 0,
            "output_video":str(out_path),"events_csv":str(csv_path)}

def main():
    ap=argparse.ArgumentParser(description="Human & PPE detection with ROI safety alerts")
    ap.add_argument("--input",default="input_videos",help="Folder containing d1.mp4 ... d4.mp4")
    ap.add_argument("--model",default="models/construction_ppe_yolo26n_best.pt")
    ap.add_argument("--roi",default="config/roi_config_normalized.json")
    ap.add_argument("--output",default="outputs")
    ap.add_argument("--imgsz",type=int,default=960)
    ap.add_argument("--conf",type=float,default=CONF)
    ap.add_argument("--device",default=None,help="e.g. 0 for CUDA, cpu for CPU, omit for auto")
    args=ap.parse_args()
    root=Path(__file__).resolve().parent
    model_path=(root/args.model).resolve()
    roi_path=(root/args.roi).resolve()
    input_dir=(root/args.input).resolve()
    out_dir=(root/args.output).resolve()
    csv_dir=out_dir/"event_logs"
    out_dir.mkdir(parents=True,exist_ok=True); csv_dir.mkdir(parents=True,exist_ok=True)
    if not model_path.is_file(): raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    if not roi_path.is_file(): raise FileNotFoundError(f"ROI config not found: {roi_path}")
    roi_config=json.loads(roi_path.read_text())
    model=YOLO(str(model_path))
    names=model.names
    for cid,label in {PERSON_ID:"Person",HELMET_ID:"helmet",NO_HELMET_ID:"no_helmet"}.items():
        actual=names.get(cid,names.get(str(cid))) if isinstance(names,dict) else names[cid]
        if str(actual).lower()!=label.lower():
            raise RuntimeError(f"Checkpoint class map mismatch at {cid}: expected {label}, found {actual}")
    videos=sorted(input_dir.glob("*.mp4"))
    if not videos: raise FileNotFoundError(f"No MP4 videos found in {input_dir}")
    summaries=[]
    for src in videos:
        key=src.stem.lower()
        if key not in roi_config: raise KeyError(f"No ROI polygon configured for video '{key}'")
        print(f"\nProcessing {src.name}")
        summaries.append(process_video(model,src,roi_config[key],out_dir,csv_dir,args.imgsz,args.device,args.conf))
        print(summaries[-1])
    summary=pd.DataFrame(summaries)
    summary.to_csv(out_dir/"video_safety_summary_v2.csv",index=False)
    print("\nCompleted. Outputs:",out_dir)

if __name__=="__main__":
    main()
