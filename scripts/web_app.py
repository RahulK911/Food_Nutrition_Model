"""Run a local browser interface for the food photo estimator."""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from predict import ROOT, load_model, predict_image


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Food photo estimator</title>
<style>
:root{color-scheme:light;--ink:#17251f;--muted:#62736a;--green:#1b6b4a;--pale:#edf5ef;--line:#dce7df}
*{box-sizing:border-box}body{margin:0;background:#f4f7f4;color:var(--ink);font:16px/1.5 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:980px;margin:38px auto;padding:0 20px}.top{margin:0 0 22px}.top h1{font-size:clamp(27px,4vw,38px);line-height:1.1;margin:0 0 10px;letter-spacing:-.03em}.top p{color:var(--muted);margin:0;max-width:700px}
.layout{display:grid;grid-template-columns:minmax(0,1.05fr) minmax(300px,.95fr);gap:18px}.card{background:white;border:1px solid var(--line);border-radius:18px;padding:22px;box-shadow:0 8px 30px #1733220b}
.drop{display:flex;min-height:285px;align-items:center;justify-content:center;overflow:hidden;border:2px dashed #bfd2c4;border-radius:14px;background:#f8fbf8;text-align:center;color:var(--muted);cursor:pointer}.drop img{display:block;max-width:100%;max-height:430px;object-fit:contain}.drop strong{display:block;color:var(--ink);font-size:18px}.drop input{display:none}.portion{display:flex;gap:12px;align-items:center;margin:18px 0}.portion label{font-weight:600}.portion input{width:125px;border:1px solid var(--line);border-radius:9px;padding:10px;font:inherit}.portion span{color:var(--muted)}button{width:100%;border:0;border-radius:10px;background:var(--green);color:white;padding:13px 18px;font:600 16px ui-sans-serif,system-ui,sans-serif;cursor:pointer}button:disabled{opacity:.6;cursor:wait}
.status{color:var(--muted);min-height:26px;margin:12px 0 0}.summary{display:grid;grid-template-columns:1fr 1fr;gap:12px}.metric{background:var(--pale);padding:15px;border-radius:12px}.metric strong{display:block;font-size:25px;line-height:1.2}.metric small{display:block;color:var(--muted);margin-top:5px}.serving{margin-top:12px;border:1px solid var(--line);border-radius:12px;padding:14px}.serving b{font-size:20px}.section-title{margin:22px 0 6px;font-size:16px}.hint{color:var(--muted);font-size:13px;margin:0 0 12px}.score{margin:11px 0}.score-row{display:flex;justify-content:space-between;gap:10px;font-size:14px;margin-bottom:5px}.bar{height:8px;border-radius:99px;background:#e7eee8;overflow:hidden}.bar i{display:block;height:100%;background:#39986b;border-radius:99px}.empty{color:var(--muted)}
@media(max-width:760px){main{margin:24px auto}.layout{grid-template-columns:1fr}.drop{min-height:220px}}
</style></head><body><main>
<header class="top"><h1>Food photo nutrition estimate</h1><p>Upload a meal photo to estimate calories and serving mass. Add a serving weight if you know it.</p></header>
<div class="layout"><section class="card">
<label class="drop" id="drop"><input id="file" type="file" accept="image/*"><span id="prompt"><strong>Choose a food photo</strong>Click here or drop an image</span><img id="preview" alt="Selected food photo" hidden></label>
<div class="portion"><label for="grams">Serving weight</label><input id="grams" type="number" min="1" step="1" placeholder="Optional"><span>grams</span></div>
<button id="run">Estimate nutrition</button><p class="status" id="status" aria-live="polite">Model runs locally in this browser app.</p>
</section><section class="card" aria-live="polite">
<div class="summary"><div class="metric"><strong id="calories">—</strong><small>estimated calories</small></div><div class="metric"><strong id="mass">—</strong><small>estimated serving mass</small></div></div>
<div class="serving" id="serving" hidden>For your entered serving: <b id="portionCalories"></b> kcal</div>
<h2 class="section-title">Likely ingredients</h2><p class="hint">Percentages are model confidence scores, not measured accuracy or calibrated probabilities.</p>
<div id="ingredients" class="empty">Your ingredient scores will appear here.</div>
</section></div>
<p class="hint" style="margin-top:18px">Nutrition from a photo is approximate. The dataset is mostly cafeteria meals, and this model has limited test data.</p>
</main><script>
const fileInput=document.querySelector('#file'),drop=document.querySelector('#drop'),preview=document.querySelector('#preview'),prompt=document.querySelector('#prompt'),run=document.querySelector('#run');let selectedFile=null;
function choose(file){if(!file)return;if(!file.type.startsWith('image/')){document.querySelector('#status').textContent='Choose an image file.';return}selectedFile=file;preview.src=URL.createObjectURL(file);preview.hidden=false;prompt.hidden=true;document.querySelector('#status').textContent=file.name}
fileInput.addEventListener('change',e=>choose(e.target.files[0]));drop.addEventListener('dragover',e=>e.preventDefault());drop.addEventListener('drop',e=>{e.preventDefault();choose(e.dataTransfer.files[0])});
run.addEventListener('click',async()=>{if(!selectedFile){document.querySelector('#status').textContent='Choose a food photo first.';return}const gramsValue=document.querySelector('#grams').value;const grams=gramsValue?Number(gramsValue):null;if(grams!==null&&(!Number.isFinite(grams)||grams<=0)){document.querySelector('#status').textContent='Enter a positive serving weight in grams.';return}run.disabled=true;run.textContent='Estimating…';document.querySelector('#status').textContent='Analyzing image…';try{const imageData=await new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result);reader.onerror=reject;reader.readAsDataURL(selectedFile)});const response=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image:imageData,portion_g:grams})});const result=await response.json();if(!response.ok)throw new Error(result.error||'Prediction failed');document.querySelector('#calories').textContent=Math.round(result.estimated_calories_kcal)+' kcal';document.querySelector('#mass').textContent=Math.round(result.estimated_mass_g)+' g';const serving=document.querySelector('#serving');if(result.calories_for_portion_kcal!==undefined){serving.hidden=false;document.querySelector('#portionCalories').textContent=Math.round(result.calories_for_portion_kcal)}else serving.hidden=true;const scores=result.ingredient_scores||[];const list=document.querySelector('#ingredients');list.className=scores.length?'':'empty';list.innerHTML=scores.length?scores.slice(0,6).map(item=>{const pct=Math.round(item.confidence*100);return `<div class="score"><div class="score-row"><span>${escapeHtml(item.name)}</span><strong>${pct}%</strong></div><div class="bar"><i style="width:${pct}%"></i></div></div>`}).join(''):'No ingredient scores are available.';document.querySelector('#status').textContent='Estimate complete.'}catch(error){document.querySelector('#status').textContent=error.message}finally{run.disabled=false;run.textContent='Estimate nutrition'}});
function escapeHtml(value){return value.replace(/[&<>"']/g,char=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]))}
</script></body></html>"""

MAX_UPLOAD_BYTES = 12 * 1024 * 1024


class Handler(BaseHTTPRequestHandler):
    runtime: dict

    def do_GET(self) -> None:
        if self.path not in ("/", "/index.html"):
            self.send_error(404)
            return
        body = PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if self.path != "/predict":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_UPLOAD_BYTES:
                raise ValueError("Image upload is empty or exceeds the 12 MB limit.")
            request = json.loads(self.rfile.read(length))
            if not isinstance(request, dict):
                raise ValueError("Invalid prediction request.")
            data_url = request.get("image", "")
            if "," not in data_url:
                raise ValueError("Image data was not received.")
            raw = base64.b64decode(data_url.split(",", 1)[1], validate=True)
            if len(raw) > MAX_UPLOAD_BYTES:
                raise ValueError("Image exceeds the 12 MB limit.")
            portion = request.get("portion_g")
            if portion is not None:
                portion = float(portion)
            with Image.open(BytesIO(raw)) as image:
                image.load()
                result = predict_image(image, self.runtime, portion)
            self.send_json(200, result)
        except (ValueError, TypeError, KeyError, json.JSONDecodeError, binascii.Error, UnidentifiedImageError, OSError) as error:
            self.send_json(400, {"error": str(error) or "Could not read this image."})

    def send_json(self, status: int, value: dict) -> None:
        body = json.dumps(value).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:
        print("[web] " + format % args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", type=Path, default=ROOT / "models/food_nutrition_model.pt")
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser automatically")
    args = parser.parse_args()
    Handler.runtime = load_model(args.model)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"Food estimator is running at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.7, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping food estimator.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
