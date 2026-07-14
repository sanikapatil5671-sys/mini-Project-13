"""
Human Detection using HOG - Single Code Project
Python + OpenCV + NumPy + Flask + HTML/CSS/JS + SQLite
Pandas/Matplotlib are optional and safely imported, so your Matplotlib ft2font
error will not stop the app. OpenCV finalThreshold keyword error is fixed.
Run: python app.py     Open: http://127.0.0.1:5000     GUI: python app.py --gui
"""
from __future__ import annotations
import argparse, base64, csv, os, sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple
import cv2, numpy as np
from flask import Flask, jsonify, render_template_string, request, send_file, url_for

pd = plt = None
PANDAS_OK = MATPLOTLIB_OK = False
try:
    import pandas as pd  # type: ignore
    PANDAS_OK = True
except Exception: pass
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore
    MATPLOTLIB_OK = True
except Exception: pass

ROOT = Path(__file__).resolve().parent
UPLOADS, RESULTS, REPORTS = ROOT/"uploads", ROOT/"results", ROOT/"reports"
DB = ROOT/"human_detection.db"
for p in (UPLOADS, RESULTS, REPORTS): p.mkdir(exist_ok=True)
app = Flask(__name__); app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
hog = cv2.HOGDescriptor(); hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

PAGE = r'''
<!DOCTYPE html><html><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Human Detection using HOG</title>
<style>
:root{--bg:#07111f;--card:rgba(255,255,255,.09);--line:rgba(255,255,255,.18);--txt:#eef6ff;--mut:#a8bed8;--g:#22c55e;--b:#38bdf8;--r:#fb7185}*{box-sizing:border-box}body{margin:0;font-family:Arial;color:var(--txt);background:radial-gradient(circle at top left,rgba(56,189,248,.35),transparent 35%),radial-gradient(circle at bottom right,rgba(34,197,94,.25),transparent 35%),linear-gradient(145deg,#07111f,#111827 55%,#020617);min-height:100vh}.wrap{max-width:1160px;margin:auto;padding:24px}.hero,.card{border:1px solid var(--line);border-radius:24px;background:var(--card);box-shadow:0 22px 70px rgba(0,0,0,.35);backdrop-filter:blur(12px)}.hero{padding:32px}h1{font-size:clamp(30px,5vw,56px);margin:16px 0 8px;line-height:1}p{color:var(--mut);line-height:1.6}.badge,.pill{display:inline-flex;border:1px solid var(--line);border-radius:999px;padding:7px 11px;color:var(--mut);background:rgba(2,6,23,.35);margin:4px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:20px}.card{padding:22px}.box{border:2px dashed rgba(255,255,255,.28);border-radius:18px;text-align:center;padding:22px;background:rgba(2,6,23,.25)}input[type=file]{width:100%;margin:14px 0;color:var(--mut)}button,.btn{border:0;border-radius:14px;padding:12px 16px;cursor:pointer;font-weight:700;color:#04111f;background:linear-gradient(135deg,var(--g),var(--b));text-decoration:none;display:inline-block}.sec{background:rgba(255,255,255,.14);color:var(--txt);border:1px solid var(--line)}.row{display:flex;flex-wrap:wrap;gap:12px;align-items:center}.status{margin-top:12px;padding:12px;border-radius:14px;background:rgba(2,6,23,.35);color:var(--mut)}img,video{width:100%;border-radius:18px;border:1px solid var(--line);background:#020617;margin-top:14px}.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.stat{border-radius:18px;padding:16px;background:rgba(255,255,255,.12);border:1px solid var(--line)}.stat b{font-size:28px;display:block}.stat span,td{color:var(--mut)}table{width:100%;border-collapse:collapse}th,td{padding:11px;border-bottom:1px solid var(--line);text-align:left}th{color:var(--txt);background:rgba(255,255,255,.08)}canvas{width:100%;height:260px;background:rgba(2,6,23,.28);border-radius:18px;border:1px solid var(--line)}.foot{text-align:center;color:var(--mut);margin:25px}@media(max-width:850px){.grid,.stats{grid-template-columns:1fr}}
</style></head><body><div class="wrap">
<section class="hero"><div class="badge">🧍 OpenCV HOG + Flask + SQLite</div><h1>Human Detection using HOG</h1><p>Upload image or capture webcam frame. Backend detects humans using OpenCV HOGDescriptor, draws 3D-style boxes, stores history in SQLite and shows JavaScript chart. Matplotlib error safe-fixed.</p><span class="pill">Python</span><span class="pill">OpenCV</span><span class="pill">NumPy</span><span class="pill">Flask</span><span class="pill">HTML CSS JS</span><span class="pill">SQLite</span></section>
<div class="grid"><section class="card"><h2>1) Upload Image</h2><div class="box"><form id="up"><input type="file" id="img" name="image" accept="image/*" required><button>Detect Humans</button></form><div class="status" id="us">Select image and click Detect Humans.</div></div><div id="preview"></div></section><section class="card"><h2>2) Webcam Capture</h2><video id="video" autoplay playsinline></video><div class="row" style="margin-top:12px"><button class="sec" onclick="startCamera()">Start Camera</button><button onclick="captureFrame()">Capture & Detect</button></div><div class="status" id="cs">Camera permission required.</div></section></div>
<div class="grid"><section class="card"><h2>Detection Result</h2><div class="stats"><div class="stat"><b id="cnt">0</b><span>Humans</span></div><div class="stat"><b id="ms">0 ms</b><span>Processing</span></div><div class="stat"><b id="src">None</b><span>Source</span></div></div><div id="result"><p>No result yet.</p></div></section><section class="card"><h2>Analytics</h2><canvas id="chart" width="800" height="320"></canvas><p>Chart uses JavaScript Canvas, so broken Matplotlib cannot crash the app.</p><div class="row"><a class="btn" href="/download-log">CSV Log</a><a class="btn" href="/matplotlib-report">Matplotlib Report</a></div></section></div>
<section class="card" style="margin-top:20px"><h2>Recent History</h2><table><thead><tr><th>Date</th><th>Source</th><th>File</th><th>Humans</th><th>Time</th></tr></thead><tbody id="hist"><tr><td colspan="5">Loading...</td></tr></tbody></table></section><div class="foot">Single app.py project for VS Code</div></div>
<script>
const up=document.getElementById('up'),img=document.getElementById('img'),preview=document.getElementById('preview'),us=document.getElementById('us'),result=document.getElementById('result'),cnt=document.getElementById('cnt'),ms=document.getElementById('ms'),src=document.getElementById('src'),hist=document.getElementById('hist'),video=document.getElementById('video');let stream=null;
img.onchange=()=>{let f=img.files[0];if(f)preview.innerHTML=`<img src="${URL.createObjectURL(f)}">`};
up.onsubmit=async e=>{e.preventDefault();let f=img.files[0];if(!f){us.textContent='Select image first';return}let d=new FormData();d.append('image',f);us.textContent='Detecting...';try{let r=await fetch('/detect',{method:'POST',body:d});show(await r.json());us.textContent='Done'}catch(err){us.textContent='Error '+err}};
async function startCamera(){let cs=document.getElementById('cs');try{stream=await navigator.mediaDevices.getUserMedia({video:true,audio:false});video.srcObject=stream;cs.textContent='Camera started'}catch(e){cs.textContent='Camera error '+e}}
async function captureFrame(){let cs=document.getElementById('cs');if(!stream){cs.textContent='Start camera first';return}let c=document.createElement('canvas');c.width=video.videoWidth||640;c.height=video.videoHeight||480;c.getContext('2d').drawImage(video,0,0,c.width,c.height);cs.textContent='Detecting...';let r=await fetch('/detect-frame',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image:c.toDataURL('image/jpeg',.92)})});show(await r.json());cs.textContent='Done'}
function show(j){if(!j.ok){result.innerHTML=`<p style="color:#fb7185">${j.error||'Failed'}</p>`;return}cnt.textContent=j.count;ms.textContent=j.processing_ms+' ms';src.textContent=j.source;result.innerHTML=`<img src="data:image/jpeg;base64,${j.result_image}"><p>${j.count} human(s) detected.</p>`;loadHistory();loadStats()}
async function loadHistory(){let j=await(await fetch('/history')).json();if(!j.rows.length){hist.innerHTML='<tr><td colspan="5">No history.</td></tr>';return}hist.innerHTML=j.rows.map(r=>`<tr><td>${r.created_at}</td><td>${r.source}</td><td>${r.filename}</td><td>${r.human_count}</td><td>${r.processing_ms} ms</td></tr>`).join('')}
async function loadStats(){let j=await(await fetch('/stats')).json();draw(j.daily)}
function draw(rows){let c=document.getElementById('chart'),x=c.getContext('2d');x.clearRect(0,0,c.width,c.height);x.fillStyle='rgba(255,255,255,.86)';x.font='18px Arial';x.fillText('Daily Human Detection Count',28,34);if(!rows||!rows.length){x.fillStyle='rgba(255,255,255,.55)';x.fillText('No data yet',28,90);return}let max=Math.max(...rows.map(r=>r.total),1),left=50,bottom=270,top=60,gap=18,bw=Math.max(32,(c.width-90)/rows.length-gap);x.strokeStyle='rgba(255,255,255,.25)';x.beginPath();x.moveTo(left,top);x.lineTo(left,bottom);x.lineTo(c.width-20,bottom);x.stroke();rows.forEach((r,i)=>{let h=(r.total/max)*(bottom-top-20),xx=left+18+i*(bw+gap),yy=bottom-h,g=x.createLinearGradient(0,yy,0,bottom);g.addColorStop(0,'#38bdf8');g.addColorStop(1,'#22c55e');x.fillStyle=g;x.fillRect(xx,yy,bw,h);x.fillStyle='rgba(255,255,255,.86)';x.font='13px Arial';x.fillText(r.total,xx+bw/2-5,yy-8);x.fillStyle='rgba(255,255,255,.55)';x.fillText(r.day.slice(5),xx-2,bottom+20)})}
loadHistory();loadStats();
</script></body></html>
'''

def init_db() -> None:
    with sqlite3.connect(DB) as con:
        con.execute("CREATE TABLE IF NOT EXISTS detections(id INTEGER PRIMARY KEY AUTOINCREMENT,created_at TEXT,source TEXT,filename TEXT,human_count INTEGER,processing_ms INTEGER,result_path TEXT)"); con.commit()
def log_detection(source: str, filename: str, count: int, ms: int, path: str) -> None:
    with sqlite3.connect(DB) as con:
        con.execute("INSERT INTO detections(created_at,source,filename,human_count,processing_ms,result_path) VALUES(?,?,?,?,?,?)",(datetime.now().strftime("%Y-%m-%d %H:%M:%S"),source,filename,count,ms,path)); con.commit()
def rows(sql: str, params: tuple = ()) -> List[Dict[str, Any]]:
    with sqlite3.connect(DB) as con:
        con.row_factory = sqlite3.Row; return [dict(r) for r in con.execute(sql, params).fetchall()]
def get_history(limit: int = 12): return rows("SELECT created_at,source,filename,human_count,processing_ms FROM detections ORDER BY id DESC LIMIT ?", (limit,))
def get_stats(): return rows("SELECT substr(created_at,1,10) day,SUM(human_count) total FROM detections GROUP BY day ORDER BY day LIMIT 10")
def allowed(name: str): return "." in name and name.rsplit(".",1)[1].lower() in {"jpg","jpeg","png","bmp","webp"}
def b64_img(img: np.ndarray):
    ok, buf = cv2.imencode(".jpg", img)
    if not ok: raise ValueError("Image encode failed")
    return base64.b64encode(buf).decode()
def decode_data_url(s: str):
    if "," in s: s = s.split(",", 1)[1]
    img = cv2.imdecode(np.frombuffer(base64.b64decode(s), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None: raise ValueError("Invalid camera image")
    return img
def resize(img: np.ndarray, max_width: int = 900):
    h, w = img.shape[:2]
    if w <= max_width: return img.copy()
    scale = max_width / float(w); return cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
def nms(boxes: List[Tuple[int,int,int,int]], threshold: float = .35):
    if not boxes: return []
    a = np.array(boxes, dtype=float); x1,y1,x2,y2 = a[:,0],a[:,1],a[:,0]+a[:,2],a[:,1]+a[:,3]
    area=(x2-x1+1)*(y2-y1+1); idxs=np.argsort(y2); pick=[]
    while len(idxs)>0:
        last=len(idxs)-1; i=idxs[last]; pick.append(i)
        xx1=np.maximum(x1[i],x1[idxs[:last]]); yy1=np.maximum(y1[i],y1[idxs[:last]])
        xx2=np.minimum(x2[i],x2[idxs[:last]]); yy2=np.minimum(y2[i],y2[idxs[:last]])
        overlap=(np.maximum(0,xx2-xx1+1)*np.maximum(0,yy2-yy1+1))/area[idxs[:last]]
        idxs=np.delete(idxs,np.concatenate(([last],np.where(overlap>threshold)[0])))
    return [boxes[int(i)] for i in pick]
def box3d(img: np.ndarray, x:int,y:int,w:int,h:int,i:int):
    cv2.rectangle(img,(x,y),(x+w,y+h),(30,220,90),3); o=8; cv2.rectangle(img,(x+o,y+o),(x+w+o,y+h+o),(255,190,40),2)
    for a,b in [((x,y),(x+o,y+o)),((x+w,y),(x+w+o,y+o)),((x,y+h),(x+o,y+h+o)),((x+w,y+h),(x+w+o,y+h+o))]: cv2.line(img,a,b,(255,190,40),2)
    cv2.rectangle(img,(x,max(0,y-30)),(x+105,y),(30,220,90),-1); cv2.putText(img,f"Human {i}",(x+8,y-9),cv2.FONT_HERSHEY_SIMPLEX,.55,(5,20,10),2)
def detect(img: np.ndarray):
    start=datetime.now(); frame=resize(img)
    
    # OpenCV 4.13+ does NOT accept keyword finalThreshold.
    # Use only stable parameters; this removes the error shown in browser.
    try:
        rects, _ = hog.detectMultiScale(frame, winStride=(8, 8), padding=(12, 12), scale=1.05)
    except TypeError:
        # Extra fallback for older OpenCV builds.
        rects, _ = hog.detectMultiScale(frame)
    boxes=nms([(int(x),int(y),int(w),int(h)) for x,y,w,h in rects if w>35 and h>70])
    out=frame.copy()
    for i,(x,y,w,h) in enumerate(boxes,1): box3d(out,x,y,w,h,i)
    cv2.rectangle(out,(12,12),(300,58),(8,17,31),-1); cv2.putText(out,f"Detected Humans: {len(boxes)}",(24,44),cv2.FONT_HERSHEY_SIMPLEX,.8,(56,189,248),2)
    return out, len(boxes), int((datetime.now()-start).total_seconds()*1000), boxes
def csv_report():
    data=get_history(1000); path=REPORTS/"detection_history.csv"
    if PANDAS_OK and pd is not None: pd.DataFrame(data).to_csv(path,index=False)
    else:
        with open(path,"w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,["created_at","source","filename","human_count","processing_ms"]); w.writeheader(); w.writerows(data)
    return path
def make_matplotlib():
    if not MATPLOTLIB_OK or plt is None: return False,None,"Matplotlib broken/not installed. Error removed: app still works without crashing."
    data=get_stats()
    if not data: return False,None,"No data for chart."
    path=REPORTS/"matplotlib_daily_report.png"; plt.figure(figsize=(8,4)); plt.bar([r["day"] for r in data],[r["total"] for r in data]); plt.title("Daily Human Detection Count"); plt.tight_layout(); plt.savefig(path); plt.close(); return True,path,"Report created"

@app.route("/")
def home(): return render_template_string(PAGE)
@app.route("/detect", methods=["POST"])
def detect_upload() -> Any:
    if "image" not in request.files: return jsonify(ok=False,error="No image uploaded"),400
    f=request.files["image"]
    if f.filename=="" or not allowed(f.filename): return jsonify(ok=False,error="Upload JPG/PNG/BMP/WEBP only"),400
    name=datetime.now().strftime("%Y%m%d_%H%M%S_")+os.path.basename(f.filename); src_path=UPLOADS/name; f.save(src_path); img=cv2.imread(str(src_path))
    if img is None: return jsonify(ok=False,error="OpenCV could not read image"),400
    out,count,ms,boxes=detect(img); out_path=RESULTS/("result_"+Path(name).stem+".jpg"); cv2.imwrite(str(out_path),out); log_detection("upload",name,count,ms,str(out_path))
    return jsonify(ok=True,source="upload",count=count,boxes=boxes,processing_ms=ms,result_image=b64_img(out))
@app.route("/detect-frame", methods=["POST"])
def detect_frame() -> Any:
    try:
        img=decode_data_url((request.get_json(silent=True) or {}).get("image","")); out,count,ms,boxes=detect(img); name=datetime.now().strftime("camera_%Y%m%d_%H%M%S.jpg"); out_path=RESULTS/("result_"+name); cv2.imwrite(str(out_path),out); log_detection("camera",name,count,ms,str(out_path)); return jsonify(ok=True,source="camera",count=count,boxes=boxes,processing_ms=ms,result_image=b64_img(out))
    except Exception as e: return jsonify(ok=False,error=str(e)),400
@app.route("/history")
def history(): return jsonify(rows=get_history())
@app.route("/stats")
def stats(): return jsonify(daily=get_stats(),pandas_ok=PANDAS_OK,matplotlib_ok=MATPLOTLIB_OK)
@app.route("/download-log")
def download_log(): return send_file(csv_report(),as_attachment=True,download_name="detection_history.csv")
@app.route("/matplotlib-report")
def matplotlib_report():
    ok,path,msg=make_matplotlib()
    if ok and path: return send_file(path,mimetype="image/png",as_attachment=True,download_name="matplotlib_daily_report.png")
    return f"<h2>{msg}</h2><p><a href='{url_for('home')}'>Back</a></p>"

def gui():
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox
        from PIL import Image, ImageTk
    except Exception as e: print("GUI requires Tkinter and Pillow:",e); return
    root=tk.Tk(); root.title("Human Detection using HOG"); root.geometry("980x650"); root.configure(bg="#07111f")
    tk.Label(root,text="Human Detection using HOG",fg="#eef6ff",bg="#07111f",font=("Arial",24,"bold")).pack(pady=16); view=tk.Label(root,bg="#020617"); view.pack(padx=18,pady=12,fill="both",expand=True); status=tk.Label(root,text="Ready",fg="#86efac",bg="#07111f",font=("Arial",13,"bold")); status.pack(pady=8)
    def open_img():
        path=filedialog.askopenfilename(filetypes=[("Images","*.jpg *.jpeg *.png *.bmp *.webp")])
        if not path: return
        img=cv2.imread(path)
        if img is None: messagebox.showerror("Error","Image read failed"); return
        out,count,ms,boxes=detect(img); out_path=RESULTS/("gui_"+datetime.now().strftime("%Y%m%d_%H%M%S.jpg")); cv2.imwrite(str(out_path),out); log_detection("tkinter",os.path.basename(path),count,ms,str(out_path)); pil=Image.fromarray(cv2.cvtColor(out,cv2.COLOR_BGR2RGB)); pil.thumbnail((920,450)); tkimg=ImageTk.PhotoImage(pil); view.configure(image=tkimg); view.image=tkimg; status.configure(text=f"Detected: {count} humans | {ms} ms")
    tk.Button(root,text="Select Image & Detect",command=open_img,bg="#22c55e",fg="#04111f",font=("Arial",13,"bold"),padx=18,pady=10).pack(pady=12); root.mainloop()

def main():
    init_db(); p=argparse.ArgumentParser(); p.add_argument("--gui",action="store_true"); p.add_argument("--host",default="127.0.0.1"); p.add_argument("--port",default=5000,type=int); a=p.parse_args()
    if a.gui: gui()
    else:
        print("Starting Human Detection HOG project..."); print(f"Pandas OK: {PANDAS_OK} | Matplotlib OK: {MATPLOTLIB_OK}"); print(f"Open: http://{a.host}:{a.port}"); app.run(host=a.host,port=a.port,debug=True)
if __name__ == "__main__": main()
