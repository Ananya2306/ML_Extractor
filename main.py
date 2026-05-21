import os
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from dotenv import load_dotenv

from pipeline import process_images
from csv_handler import append_record, read_all, delete_record, CSV_FILE

load_dotenv()

app = FastAPI(title="ML SIM/Plate/IMEI Extractor")
ALLOWED = {"image/jpeg", "image/jpg", "image/png", "image/webp"}

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>ML Extractor — SIM / Plate / IMEI</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',sans-serif;background:#0a0f1e;color:#e2e8f0;
     min-height:100vh;display:flex;flex-direction:column;align-items:center;padding:36px 20px}
h1{font-size:1.9rem;color:#38bdf8;margin-bottom:6px}
.sub{color:#64748b;margin-bottom:8px;font-size:.9rem}
.tag{display:inline-flex;align-items:center;gap:6px;background:#1e293b;
     border:1px solid #334155;border-radius:99px;padding:4px 12px;font-size:.78rem;color:#94a3b8;margin-bottom:28px}
.tag span{color:#38bdf8;font-weight:600}

.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;
      width:100%;max-width:880px;margin-bottom:24px}
.box{background:#1e293b;border:2px dashed #334155;border-radius:14px;
     padding:22px 14px;text-align:center;cursor:pointer;transition:all .2s;position:relative}
.box:hover{border-color:#38bdf8}
.box .ico{font-size:2.2rem;margin-bottom:8px}
.box label{font-weight:700;display:block;margin-bottom:3px}
.box .hint{font-size:.75rem;color:#475569}
.box input{position:absolute;inset:0;opacity:0;cursor:pointer;width:100%;height:100%}
.prev{margin-top:10px;position:relative;z-index:2;pointer-events:none}.prev img{max-width:100%;max-height:90px;border-radius:8px;object-fit:contain}

.model-pills{display:flex;gap:10px;margin-bottom:24px;flex-wrap:wrap;justify-content:center}
.pill{background:#0f172a;border:1px solid #1e3a5f;border-radius:8px;padding:8px 14px;font-size:.78rem}
.pill .m{color:#38bdf8;font-weight:700}.pill .d{color:#64748b;font-size:.72rem;margin-top:2px}

button#btn{background:linear-gradient(135deg,#0ea5e9,#6366f1);border:none;
           color:#fff;font-size:1rem;font-weight:700;padding:14px 42px;
           border-radius:12px;cursor:pointer;transition:.2s;letter-spacing:.02em}
button#btn:hover{opacity:.88}
button#btn:disabled{background:#1e293b;color:#475569;cursor:not-allowed}

#status{margin-top:16px;font-size:.92rem}

.result{background:#1e293b;border-radius:14px;padding:24px 28px;margin-top:24px;width:100%;max-width:880px}
.result h2{color:#38bdf8;margin-bottom:18px;font-size:1.1rem}
.fields{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.field{background:#0f172a;border-radius:10px;padding:14px}
.field .lbl{font-size:.7rem;color:#475569;text-transform:uppercase;letter-spacing:.06em}
.field .val{font-size:1.05rem;font-weight:700;margin-top:4px;word-break:break-all}
.field .conf{font-size:.72rem;color:#64748b;margin-top:3px}
.conf-bar{height:3px;background:#1e293b;border-radius:3px;margin-top:5px}
.conf-fill{height:3px;border-radius:3px;background:linear-gradient(90deg,#0ea5e9,#6366f1)}

.hist{background:#1e293b;border-radius:14px;padding:20px 28px;margin-top:16px;width:100%;max-width:880px}
.hist h2{color:#38bdf8;margin-bottom:14px;font-size:1rem}
table{width:100%;border-collapse:collapse;font-size:.82rem}
th{background:#0f172a;color:#94a3b8;padding:8px 10px;text-align:left;font-weight:600}
td{padding:8px 10px;border-top:1px solid #0f172a}
tr:hover td{background:#16213e22}

.btn-del{background:#7f1d1d;border:none;color:#fca5a5;padding:4px 10px;
         border-radius:6px;cursor:pointer;font-size:.75rem;font-weight:600;transition:.2s}
.btn-del:hover{background:#991b1b;color:#fff}

.bottom-row{display:flex;gap:10px;margin-top:12px;align-items:center}
.dl{display:inline-block;padding:8px 18px;background:#0f172a;border:1px solid #334155;
    border-radius:8px;color:#38bdf8;text-decoration:none;font-size:.82rem;font-weight:600}
.dl:hover{background:#1e293b}
.btn-del-all{background:#450a0a;border:1px solid #7f1d1d;color:#fca5a5;
             padding:8px 18px;border-radius:8px;cursor:pointer;font-size:.82rem;font-weight:600}
.btn-del-all:hover{background:#7f1d1d;color:#fff}
</style>
</head>
<body>
<h1>🧠 ML SIM / Plate / IMEI Extractor</h1>
<p class="sub">3 images upload karo — AI automatically detect & extract karega</p>
<div class="tag">
  <span>CLIP</span> Image Classification &nbsp;+&nbsp;
  <span>YOLOv8</span> Plate Detection &nbsp;+&nbsp;
  <span>PaddleOCR</span> Text Extraction
</div>

<div class="model-pills">
  <div class="pill"><div class="m">CLIP ViT-B/32</div><div class="d">Zero-shot image classification</div></div>
  <div class="pill"><div class="m">YOLOv8n</div><div class="d">License plate region detection</div></div>
  <div class="pill"><div class="m">PaddleOCR (SVTR)</div><div class="d">Scene text recognition</div></div>
  <div class="pill"><div class="m">DB-Net</div><div class="d">Text bounding box detection</div></div>
</div>

<div class="grid">
  <div class="box">
    <div class="ico">📶</div><label>SIM Card</label>
    <div class="hint">ICCID / SIM number</div>
    <input type="file" id="i1" accept="image/*" onchange="preview(this,'p1')">
    <div class="prev" id="p1"></div>
  </div>
  <div class="box">
    <div class="ico">🚗</div><label>Number Plate</label>
    <div class="hint">Vehicle registration</div>
    <input type="file" id="i2" accept="image/*" onchange="preview(this,'p2')">
    <div class="prev" id="p2"></div>
  </div>
  <div class="box">
    <div class="ico">📟</div><label>Device / IMEI</label>
    <div class="hint">15-digit IMEI</div>
    <input type="file" id="i3" accept="image/*" onchange="preview(this,'p3')">
    <div class="prev" id="p3"></div>
  </div>
</div>

<button id="btn" onclick="submit()">🔍 Run ML Pipeline</button>
<div id="status"></div>

<div class="result" id="res" style="display:none">
  <h2>✅ Extracted Results</h2>
  <div class="fields">
    <div class="field">
      <div class="lbl">SIM Number</div>
      <div class="val" id="rSim">—</div>
      <div class="conf" id="cSim"></div>
      <div class="conf-bar"><div class="conf-fill" id="bSim" style="width:0%"></div></div>
    </div>
    <div class="field">
      <div class="lbl">Number Plate</div>
      <div class="val" id="rPlate">—</div>
      <div class="conf" id="cPlate"></div>
      <div class="conf-bar"><div class="conf-fill" id="bPlate" style="width:0%"></div></div>
    </div>
    <div class="field">
      <div class="lbl">IMEI</div>
      <div class="val" id="rImei">—</div>
      <div class="conf" id="cImei"></div>
      <div class="conf-bar"><div class="conf-fill" id="bImei" style="width:0%"></div></div>
    </div>
  </div>
</div>

<div class="hist" id="hist" style="display:none">
  <h2>📋 All Records</h2>
  <div id="tbl"></div>
  <div class="bottom-row">
    <a class="dl" href="/download-csv" download>⬇ Download CSV</a>
    <button class="btn-del-all" onclick="deleteAll()">🗑 Delete All Records</button>
  </div>
</div>

<script>
function preview(inp,pid){
  const f=inp.files[0];if(!f)return;
  const r=new FileReader();
  r.onload=e=>{
    document.getElementById(pid).innerHTML=
      `<img src="${e.target.result}">
       <div style="font-size:.7rem;color:#34d399;margin-top:4px">✅ ${f.name.substring(0,20)}</div>`;
  };
  r.readAsDataURL(f);
}



async function submit(){
  const f1=document.getElementById('i1').files[0];
  const f2=document.getElementById('i2').files[0];
  const f3=document.getElementById('i3').files[0];
  if(!f1||!f2||!f3){setStatus('⚠️ Select all 3 Images','#f59e0b');return;}
  const btn=document.getElementById('btn');
  btn.disabled=true;
  setStatus('⏳ ML pipeline ... CLIP → YOLOv8 → PaddleOCR','#94a3b8');
  const fd=new FormData();
  fd.append('images',f1);fd.append('images',f2);fd.append('images',f3);
  try{
    const r=await fetch('/upload',{method:'POST',body:fd});
    const d=await r.json();
    if(!r.ok)throw new Error(d.detail||'Error');
    document.getElementById('rSim').textContent = d.sim || '❌ Not found';
    document.getElementById('rPlate').textContent = d.plate || '❌ Not found';
    document.getElementById('rImei').textContent = d.imei || '❌ Not found';    
    document.getElementById('res').style.display='block';
    setStatus(`✅ Saved! Record ID: ${d.record_id}`,'#34d399');
    loadHistory();
  }catch(e){
    setStatus('❌ '+e.message,'#f87171');
  }finally{btn.disabled=false;}
}

function setStatus(m,c){
  const el=document.getElementById('status');
  el.textContent=m;el.style.color=c;
}

async function deleteRecord(id){
  if(!confirm(`Record #${id} ARE YOU SURE YOU WANT TO DELETE IT ?`))return;
  const r=await fetch(`/records/${id}`,{method:'DELETE'});
  const d=await r.json();
  if(r.ok){
    setStatus(`🗑 Record #${id} deleted`,'#f87171');
    loadHistory();
  } else {
    alert('Delete failed: '+d.detail);
  }
}

async function deleteAll(){
  if(!confirm('ARE YOU SURE THAT YOU WANT TO DELETE ALL RECORDS ? CSV WILL ALSO BE CLEARED!'))return;
  const r=await fetch('/records',{method:'DELETE'});
  const d=await r.json();
  if(r.ok){
    setStatus('🗑 ALL RECORDS','#f87171');
    document.getElementById('hist').style.display='none';
  } else {
    alert('Delete failed: '+d.detail);
  }
}

async function loadHistory(){
  const r=await fetch('/records');
  const data=await r.json();
  if(!data.length){
    document.getElementById('hist').style.display='none';
    return;
  }
  let h=`<table><thead><tr>
    <th>#</th><th>SIM Number</th><th>Number Plate</th><th>IMEI</th>
  </tr></thead><tbody>`;
  data.forEach(r=>{
    h+=`<tr>
      <td>${r.id}</td>
      <td>${r.sim_number||'—'}</td>
      <td>${r.plate_no||'—'}</td>
      <td>${r.imei||'—'}</td>
      <td>${r.created_at}</td>
      <td><button class="btn-del" onclick="deleteRecord(${r.id})">🗑 Delete</button></td>
    </tr>`;
  });
  h+='</tbody></table>';
  document.getElementById('tbl').innerHTML=h;
  document.getElementById('hist').style.display='block';
}

window.onload=loadHistory;
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def home():
    return HTML


@app.post("/upload")
async def upload(images: list[UploadFile] = File(...)):
    if len(images) != 3:
        raise HTTPException(400, "Exactly 3 images required.")
    raw_images = []
    for img in images:
        if img.content_type not in ALLOWED:
            raise HTTPException(400, f"Unsupported type: {img.content_type}")
        raw_images.append(await img.read())
    result    = process_images(raw_images)
    record_id = append_record(result)
    return {
        "record_id":        record_id,
        "sim":              result["sim"],
        "plate":            result["plate"],
        "imei":             result["imei"],
        "status":           "saved",
    }


@app.get("/records")
async def get_records():
    return read_all()


@app.delete("/records/{record_id}")
async def delete_one(record_id: int):
    success = delete_record(record_id)
    if not success:
        raise HTTPException(404, f"Record #{record_id} not found.")
    return {"status": "deleted", "id": record_id}


@app.delete("/records")
async def delete_all_records():
    delete_record(None)   # None = delete all
    return {"status": "all deleted"}


@app.get("/download-csv")
async def download_csv():
    if not os.path.exists(CSV_FILE):
        raise HTTPException(404, "No CSV yet.")
    return FileResponse(CSV_FILE, media_type="text/csv", filename="records.csv")