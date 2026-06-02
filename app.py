"""
Simple Flask web app to test the trained model in a browser.
Run: python3 app.py
Open: http://localhost:5000
"""

from flask import Flask, request, jsonify, render_template_string
import torch
import tiktoken
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate import load_model, generate, get_device

app = Flask(__name__)

CKPT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wiki_model.pt")

device    = get_device()
tokenizer = tiktoken.get_encoding("gpt2")
model     = load_model(CKPT_PATH, device)
print(f"Model loaded on {device}")

HTML = """
<!DOCTYPE html>
<html>
<head>
  <title>GPT — From Scratch</title>
  <style>
    body { font-family: monospace; max-width: 800px; margin: 60px auto; padding: 0 20px; background: #0d0d0d; color: #e0e0e0; }
    h1   { color: #7eb8f7; margin-bottom: 4px; }
    p.sub{ color: #888; font-size:13px; margin-top:0; margin-bottom:30px; }
    label{ display:block; margin-bottom:6px; color:#aaa; font-size:13px; }
    textarea, input[type=number], input[type=range] { width:100%; box-sizing:border-box; background:#1a1a1a; color:#e0e0e0; border:1px solid #333; border-radius:6px; padding:10px; font-family:monospace; }
    textarea { height:80px; resize:vertical; }
    .row  { display:flex; gap:20px; margin:14px 0; }
    .col  { flex:1; }
    button{ margin-top:16px; padding:12px 28px; background:#7eb8f7; color:#000; border:none; border-radius:6px; cursor:pointer; font-size:15px; font-weight:bold; }
    button:hover { background:#a8d0ff; }
    #output { margin-top:24px; background:#111; border:1px solid #2a2a2a; border-radius:8px; padding:18px; white-space:pre-wrap; min-height:120px; color:#c8e6c9; line-height:1.6; }
    .tag  { display:inline-block; background:#1e3a5f; color:#7eb8f7; border-radius:4px; padding:2px 8px; font-size:11px; margin-bottom:10px; }
    .spinner { display:none; color:#888; margin-top:10px; }
  </style>
</head>
<body>
  <h1>GPT — Trained From Scratch</h1>
  <p class="sub">WikiText-2 · 29M params · MPS (M4)</p>

  <label>Prompt</label>
  <textarea id="prompt">The history of the Roman Empire</textarea>

  <div class="row">
    <div class="col">
      <label>Tokens to generate: <span id="tokval">100</span></label>
      <input type="range" id="tokens" min="20" max="300" value="100" oninput="document.getElementById('tokval').innerText=this.value">
    </div>
    <div class="col">
      <label>Temperature (lower = focused): <span id="tempval">0.8</span></label>
      <input type="range" id="temp" min="0.3" max="1.5" step="0.05" value="0.8" oninput="document.getElementById('tempval').innerText=this.value">
    </div>
    <div class="col">
      <label>Top-k: <span id="topkval">40</span></label>
      <input type="range" id="topk" min="1" max="100" value="40" oninput="document.getElementById('topkval').innerText=this.value">
    </div>
  </div>

  <button onclick="run()">Generate</button>
  <div class="spinner" id="spin">Generating...</div>

  <div id="output">Output will appear here...</div>

  <script>
    async function run() {
      const prompt = document.getElementById('prompt').value;
      const tokens = parseInt(document.getElementById('tokens').value);
      const temp   = parseFloat(document.getElementById('temp').value);
      const topk   = parseInt(document.getElementById('topk').value);
      document.getElementById('output').innerText = '';
      document.getElementById('spin').style.display = 'block';
      const res = await fetch('/generate', {
        method: 'POST',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify({prompt, tokens, temp, topk})
      });
      const data = await res.json();
      document.getElementById('spin').style.display = 'none';
      document.getElementById('output').innerText = data.output || data.error;
    }
  </script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/generate", methods=["POST"])
def generate_endpoint():
    data = request.get_json()
    try:
        output = generate(
            model=model,
            tokenizer=tokenizer,
            prompt=data.get("prompt", "The"),
            device=device,
            max_new_tokens=int(data.get("tokens", 100)),
            temperature=float(data.get("temp", 0.8)),
            top_k=int(data.get("topk", 40)),
            top_p=0.95,
        )
        return jsonify({"output": output})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("Open http://localhost:5000 in your browser")
    app.run(debug=False, port=5000)
