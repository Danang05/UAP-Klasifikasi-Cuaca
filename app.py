import base64, io, json
import numpy as np
from flask import Flask, render_template_string, request, send_from_directory
from PIL import Image, ImageOps
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
INFO = json.load(open("artifacts/info.json"))
NAMA = {"dew": "Embun", "fogsmog": "Kabut/asap", "frost": "Embun beku", "glaze": "Lapisan es",
        "hail": "Hujan es", "lightning": "Petir", "rain": "Hujan", "rainbow": "Pelangi",
        "rime": "Es rime", "sandstorm": "Badai pasir", "snow": "Salju"}
MODELS = {"MobileNetV2": "mobilenetv2", "CNN": "cnn"}

def predict(img, key):
    it = Interpreter(model_path=f"artifacts/{key}.tflite")
    it.allocate_tensors()
    x = np.asarray(img.resize((224, 224), Image.BILINEAR), np.float32)[None]
    it.set_tensor(it.get_input_details()[0]["index"], x)
    it.invoke()
    out = [it.get_tensor(d["index"]) for d in it.get_output_details()]
    feat = next(o for o in out if o.ndim == 4)[0]
    prob = next(o for o in out if o.ndim == 2)[0]
    return prob, feat

def heatmap(img, feat, weights):
    cam = np.maximum(feat @ weights, 0)
    cam = cam / (cam.max() + 1e-8)
    cam = np.asarray(Image.fromarray(np.uint8(cam * 255)).resize(img.size, Image.BILINEAR), np.float32) / 255
    base = np.asarray(img, np.float32)
    alpha = cam[..., None] * 0.6
    return Image.fromarray(np.uint8(base * (1 - alpha) + np.array([255, 40, 0]) * alpha))

def uri(img):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

HALAMAN = r"""<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Baca Langit: klasifikasi cuaca</title>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,400;12..96,700&display=swap" rel="stylesheet">
{% set tema = {'Embun':['#14532d','#7fbf9a'],'Kabut/asap':['#4b5563','#b6bec8'],'Embun beku':['#1e4e6e','#a9d6e8'],
'Lapisan es':['#155e75','#a5e3ee'],'Hujan es':['#334155','#94a9c4'],'Petir':['#1e1b4b','#7c6fd6'],'Hujan':['#17324d','#5b86ad'],
'Pelangi':['#1d4ed8','#f0a6c8'],'Es rime':['#3b5578','#cddcf0'],'Badai pasir':['#7c3f12','#e2a862'],'Salju':['#2f4f75','#dbe8f6']} %}
{% set juara = 'CNN' if metrics['CNN'].f1_macro > metrics['MobileNetV2'].f1_macro else 'MobileNetV2' %}
{% set utama = (hasil|selectattr('model','equalto',juara)|first) if hasil else none %}
{% set warna = tema.get(utama.top[0][0], ['#1f3f66','#8fbbd9']) if utama else ['#1f3f66','#8fbbd9'] %}
<style>
:root{--a:{{ warna[0] }};--b:{{ warna[1] }};--tinta:#122033}
*{box-sizing:border-box}
body{margin:0;font-family:'Bricolage Grotesque',system-ui,sans-serif;color:var(--tinta);background:#f3f6f9;line-height:1.5}
header{background:linear-gradient(165deg,var(--a) 20%,var(--b));color:#fff;padding:56px 20px 110px}
.isi{max-width:960px;margin:auto}
h1{font-size:clamp(2.4rem,8vw,4.8rem);line-height:1;margin:0 0 12px;letter-spacing:-.02em}
main{max-width:960px;margin:-70px auto 0;padding:0 20px 48px}
.panel{background:#fff;border-radius:20px;padding:24px;box-shadow:0 12px 32px #12203322;margin-bottom:28px}
#zona{display:block;border:2px dashed #9fb0c2;border-radius:14px;padding:32px;text-align:center;cursor:pointer}
#zona.aktif,#zona:hover,#zona:focus-within{border-color:var(--a);background:#eef4fa}
#zona input{position:absolute;opacity:0;width:1px}
#pratinjau{max-height:260px;max-width:100%;border-radius:12px;margin-top:12px}
button{font:inherit;font-weight:700;background:var(--a);color:#fff;border:0;border-radius:10px;padding:13px 26px;margin-top:16px;cursor:pointer;width:100%}
.vonis{font-size:clamp(2rem,6vw,3.4rem);margin:0;line-height:1.1}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:24px}
.tumpuk{position:relative}.tumpuk img{display:block;width:100%;border-radius:12px}
.tumpuk .cam{position:absolute;inset:0}
input[type=range]{width:100%;accent-color:var(--a)}
.bar{height:10px;background:#e3e9f0;border-radius:9px;margin:2px 0 10px}.bar i{display:block;height:100%;background:var(--a);border-radius:9px}
.baris{display:flex;justify-content:space-between}
.gulir{overflow-x:auto}table{width:100%;border-collapse:collapse}td,th{padding:10px;border-bottom:1px solid #dde4ec;text-align:left}
summary{cursor:pointer;font-weight:700;margin-top:16px}
details img{width:100%;margin-top:12px}
</style>
</head>
<body>
<header><div class="isi"><h1>Baca Langit</h1><p>Unggah foto, lalu CNN dan MobileNetV2 menebak fenomena cuacanya dari 11 pilihan.</p></div></header>
<main>
<form class="panel" method="post" enctype="multipart/form-data">
  <label id="zona"><input type="file" name="foto" accept="image/*" required>
    <strong id="teks">Seret foto ke sini atau klik untuk memilih</strong><br><small>JPG atau PNG, maksimal 8 MB</small><br>
    <img id="pratinjau" alt="Pratinjau foto" hidden></label>
  <button>Baca foto</button>
  {% if error %}<p role="alert">{{ error }}</p>{% endif %}
</form>

{% if hasil %}
<section class="panel" id="hasil">
  <p class="vonis">{{ utama.top[0][0] }}</p>
  <p>{% if hasil[0].top[0][0] == hasil[1].top[0][0] %}Kedua model sepakat.{% else %}Kedua model berbeda pendapat. Kesimpulan memakai {{ juara }}, yang F1-nya lebih tinggi pada data uji.{% endif %}
  {% if utama.top[0][1] < 60 %}Keyakinannya rendah, jadi coba foto yang lebih jelas.{% endif %}</p>
  <label>Kekuatan Grad-CAM (geser ke kiri untuk melihat foto asli)
    <input type="range" id="geser" min="0" max="100" value="100"></label>
  <div class="grid">
  {% for h in hasil %}
    <div>
      <h2>{{ h.model }}: {{ h.top[0][0] }}</h2>
      <div class="tumpuk"><img src="{{ asli }}" alt="Foto asli"><img class="cam" src="{{ h.cam }}" alt="Grad-CAM {{ h.model }}"></div>
      {% for nama, p in h.top %}<div class="baris"><span>{{ nama }}</span><strong>{{ '%.1f'|format(p) }}%</strong></div><div class="bar"><i style="width:{{ p }}%"></i></div>{% endfor %}
    </div>
  {% endfor %}
  </div>
</section>
{% endif %}

<section class="panel">
  <h2>Perbandingan pada data uji</h2>
  <div class="gulir"><table><tr><th>Model</th><th>Accuracy</th><th>F1 macro</th><th>Parameter</th></tr>
  {% for n, m in metrics.items() %}<tr><td>{{ n }}</td><td>{{ '%.2f'|format(m.accuracy*100) }}%</td><td>{{ '%.2f'|format(m.f1_macro*100) }}%</td><td>{{ '{:,}'.format(m.parameter) }}</td></tr>{% endfor %}
  </table></div>
  {% for file, judul in [('distribusi','Distribusi data'),('cm_MobileNetV2','Confusion matrix MobileNetV2'),('cm_CNN','Confusion matrix CNN'),('kurva_MobileNetV2','Kurva latih MobileNetV2'),('kurva_CNN','Kurva latih CNN')] %}
  <details><summary>{{ judul }}</summary><img src="/grafik/{{ file }}" alt="{{ judul }}" loading="lazy"></details>
  {% endfor %}
  <p>Model hanya mengenal 11 fenomena. Foto di luar itu tetap dipaksa masuk salah satunya.</p>
</section>
</main>
<script>
const zona=document.getElementById('zona'), input=zona.querySelector('input'), pra=document.getElementById('pratinjau');
function tampil(){const f=input.files[0];if(!f)return;pra.src=URL.createObjectURL(f);pra.hidden=false;document.getElementById('teks').textContent=f.name}
input.onchange=tampil;
['dragenter','dragover'].forEach(e=>zona.addEventListener(e,v=>{v.preventDefault();zona.classList.add('aktif')}));
['dragleave','drop'].forEach(e=>zona.addEventListener(e,v=>{v.preventDefault();zona.classList.remove('aktif')}));
zona.addEventListener('drop',v=>{input.files=v.dataTransfer.files;tampil()});
document.querySelector('form').onsubmit=e=>{e.target.querySelector('button').textContent='Membaca foto…'};
const geser=document.getElementById('geser');
if(geser){geser.oninput=()=>document.querySelectorAll('.cam').forEach(i=>i.style.opacity=geser.value/100);document.getElementById('hasil').scrollIntoView()}
</script>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    hasil, error, asli = [], None, None
    if request.method == "POST":
        try:
            img = ImageOps.exif_transpose(Image.open(request.files["foto"].stream)).convert("RGB")
            img.thumbnail((640, 640))
        except Exception:
            error = "File tidak bisa dibaca. Unggah foto JPG atau PNG."
        else:
            asli = uri(img)
            for nama, key in MODELS.items():
                prob, feat = predict(img, key)
                top = prob.argsort()[::-1][:3]
                w = np.load(f"artifacts/{key}_w.npy")[:, top[0]]
                hasil.append({"model": nama, "cam": uri(heatmap(img, feat, w)),
                              "top": [(NAMA.get(INFO["classes"][i], INFO["classes"][i]), float(prob[i]) * 100) for i in top]})
    return render_template_string(HALAMAN, hasil=hasil, error=error, asli=asli, metrics=INFO["metrics"])

@app.route("/grafik/<any(distribusi, cm_CNN, cm_MobileNetV2, kurva_CNN, kurva_MobileNetV2):nama>")
def grafik(nama):
    return send_from_directory("artifacts", f"{nama}.png")

if __name__ == "__main__":
    app.run(debug=False)