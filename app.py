"""
Genesis-165M — Web Interface
Run: python3 app.py
Open: http://localhost:5000
"""

from flask import Flask, request, jsonify, render_template_string
import torch, tiktoken, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate import load_model, generate, get_device

app = Flask(__name__)

CKPT_PATH = os.environ.get(
    "GENESIS_CKPT",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_model.pt"),
)
device    = get_device()
tokenizer = tiktoken.get_encoding("gpt2")
model     = load_model(CKPT_PATH, device)
print(f"Genesis-165M loaded on {device}")

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>GENESIS-165M</title>
  <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;600&display=swap" rel="stylesheet">
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

    :root {
      --bg:          #020c02;
      --surface:     #030e03;
      --panel:       #030e03;
      --border:      #0d3d0d;
      --green:       #00ff41;
      --green-dim:   #1a7a2e;
      --green-mid:   #4aff6e;
      --green-glow:  rgba(0,255,65,0.1);
      --font:        'JetBrains Mono', 'Courier New', monospace;
    }

    html, body {
      height: 100%;
      overflow: hidden;
    }

    body {
      font-family: var(--font);
      background: var(--bg);
      color: var(--green);
      display: flex;
      flex-direction: column;
      height: 100vh;
      text-transform: uppercase;
      position: relative;
    }

    /* Global scanline overlay */
    body::after {
      content: '';
      position: fixed;
      inset: 0;
      background: repeating-linear-gradient(
        transparent 0px,
        transparent 1px,
        rgba(0,255,65,0.015) 1px,
        rgba(0,255,65,0.015) 2px
      );
      background-size: 100% 2px;
      pointer-events: none;
      z-index: 9999;
    }

    /* Green vignette */
    body::before {
      content: '';
      position: fixed;
      inset: 0;
      background: radial-gradient(ellipse at center, transparent 55%, rgba(0,10,0,0.75) 100%);
      pointer-events: none;
      z-index: 9998;
    }

    /* ══ HEADER ══════════════════════════════════════════ */
    header {
      flex-shrink: 0;
      height: 48px;
      padding: 0 20px;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      position: relative;
      z-index: 10;
    }

    .logo {
      font-size: 13px;
      font-weight: 600;
      letter-spacing: 0.25em;
      color: var(--green);
      text-shadow: 0 0 20px rgba(0,255,65,0.6);
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .logo-bracket { color: var(--green-dim); }

    .ready-badge {
      display: flex;
      align-items: center;
      gap: 6px;
      font-size: 9px;
      color: var(--green);
      letter-spacing: 0.2em;
    }
    .ready-dot {
      width: 6px; height: 6px;
      background: var(--green);
      box-shadow: 0 0 8px var(--green);
      flex-shrink: 0;
      animation: slowpulse 2.5s ease-in-out infinite;
    }
    .ready-dot.processing {
      background: #ffaa00;
      box-shadow: 0 0 8px #ffaa00;
      animation: fastpulse 0.5s linear infinite;
    }
    @keyframes slowpulse  { 0%,100%{opacity:1} 50%{opacity:0.25} }
    @keyframes fastpulse  { 0%,100%{opacity:1} 50%{opacity:0.15} }

    .chips {
      display: flex;
      gap: 6px;
    }
    .chip {
      font-size: 9px;
      letter-spacing: 0.1em;
      color: var(--green-dim);
      background: rgba(0,255,65,0.06);
      border: 1px solid var(--border);
      padding: 3px 8px;
    }
    .chip b { color: var(--green); font-weight: 400; }

    /* ══ LAYOUT ══════════════════════════════════════════ */
    .layout {
      flex: 1;
      display: flex;
      overflow: hidden;
      min-height: 0;
    }

    /* ══ SIDEBAR ═════════════════════════════════════════ */
    .sidebar {
      width: 220px;
      min-width: 220px;
      flex-shrink: 0;
      background: var(--panel);
      border-right: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      overflow: hidden;
      transition: width 0.2s, min-width 0.2s;
      position: relative;
      z-index: 5;
    }
    .sidebar.collapsed {
      width: 34px;
      min-width: 34px;
    }

    .sidebar-hdr {
      flex-shrink: 0;
      height: 36px;
      padding: 0 10px;
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      cursor: pointer;
      user-select: none;
    }
    .sidebar-hdr:hover { background: rgba(0,255,65,0.03); }
    .sidebar-title {
      font-size: 9px;
      letter-spacing: 0.15em;
      color: var(--green-dim);
      white-space: nowrap;
    }
    .sidebar-arrow {
      font-size: 9px;
      color: var(--green-dim);
      flex-shrink: 0;
    }
    .sidebar.collapsed .sidebar-title { opacity: 0; }

    .sidebar-body {
      padding: 16px 12px;
      display: flex;
      flex-direction: column;
      gap: 20px;
      overflow-y: auto;
      scrollbar-width: none;
    }
    .sidebar.collapsed .sidebar-body { display: none; }

    .param {}
    .param-top {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 7px;
    }
    .param-name {
      font-size: 9px;
      letter-spacing: 0.15em;
      color: var(--green-dim);
    }
    .param-val {
      font-size: 10px;
      font-weight: 600;
      color: var(--green);
      text-shadow: 0 0 6px rgba(0,255,65,0.5);
      min-width: 32px;
      text-align: right;
    }

    input[type=range] {
      -webkit-appearance: none;
      appearance: none;
      width: 100%;
      height: 2px;
      background: var(--border);
      border-radius: 0;
      outline: none;
      cursor: pointer;
    }
    input[type=range]::-webkit-slider-thumb {
      -webkit-appearance: none;
      appearance: none;
      width: 10px;
      height: 10px;
      background: var(--green);
      border-radius: 0;
      cursor: pointer;
      box-shadow: 0 0 6px var(--green);
    }
    input[type=range]::-moz-range-thumb {
      width: 10px;
      height: 10px;
      background: var(--green);
      border-radius: 0;
      border: none;
      cursor: pointer;
      box-shadow: 0 0 6px var(--green);
    }

    .param-desc {
      margin-top: 5px;
      font-size: 8px;
      color: var(--green-dim);
      letter-spacing: 0.08em;
      line-height: 1.6;
    }

    /* ══ TERMINAL PANE ═══════════════════════════════════ */
    .terminal-pane {
      flex: 1;
      display: flex;
      flex-direction: column;
      overflow: hidden;
      min-width: 0;
    }

    .terminal {
      flex: 1;
      overflow-y: auto;
      padding: 24px;
      background: var(--bg);
      position: relative;
      scrollbar-width: thin;
      scrollbar-color: var(--border) transparent;
    }
    ::-webkit-scrollbar { width: 4px; }
    ::-webkit-scrollbar-thumb { background: var(--border); }
    ::-webkit-scrollbar-track { background: transparent; }

    /* boot block */
    .boot {
      font-size: 11px;
      letter-spacing: 0.08em;
      line-height: 2.2;
      color: var(--green-mid);
      margin-bottom: 4px;
    }
    .boot .key  { color: var(--green-dim); display: inline-block; width: 26ch; }
    .boot .val  { color: var(--green); }
    .boot .oper {
      color: var(--green);
      text-shadow: 0 0 10px var(--green);
    }

    .ready-prompt {
      font-size: 10px;
      letter-spacing: 0.1em;
      color: var(--green-dim);
      margin-top: 8px;
      animation: slowpulse 2.5s ease-in-out infinite;
    }

    .divider {
      height: 1px;
      background: var(--border);
      margin: 20px 0;
    }

    /* message blocks */
    .msg {
      margin-bottom: 22px;
    }
    .msg-role {
      font-size: 9px;
      letter-spacing: 0.2em;
      margin-bottom: 6px;
    }
    .msg-role.user    { color: var(--green-dim); }
    .msg-role.user::before    { content: '//  '; }
    .msg-role.genesis { color: var(--green-mid); }
    .msg-role.genesis::before { content: '▶   '; }

    .msg-text {
      font-size: 13px;
      line-height: 1.8;
      letter-spacing: 0.05em;
      white-space: pre-wrap;
      word-break: break-word;
      font-weight: 300;
    }
    .msg-text.user-text    { color: var(--green-dim); }
    .msg-text.genesis-text { color: var(--green); }

    .cursor-block {
      display: inline-block;
      width: 9px;
      height: 14px;
      background: var(--green);
      margin-left: 2px;
      vertical-align: middle;
      box-shadow: 0 0 8px var(--green);
      animation: blink 1s step-end infinite;
    }
    @keyframes blink { 0%,49%{opacity:1} 50%,100%{opacity:0} }

    /* ══ INPUT BAR ═══════════════════════════════════════ */
    .input-bar {
      flex-shrink: 0;
      padding: 12px 24px 16px;
      background: #010801;
      border-top: 1px solid var(--border);
    }

    .input-shell {
      display: flex;
      align-items: center;
      border: 1px solid var(--green-dim);
      background: var(--bg);
      height: 48px;
      padding: 0 16px;
      gap: 10px;
      transition: border-color 0.2s, box-shadow 0.2s;
    }
    .input-shell:focus-within {
      border-color: var(--green);
      box-shadow: 0 0 16px rgba(0,255,65,0.12), inset 0 0 10px rgba(0,255,65,0.03);
    }

    .prefix {
      font-size: 14px;
      font-weight: 600;
      color: var(--green);
      text-shadow: 0 0 8px rgba(0,255,65,0.7);
      flex-shrink: 0;
      letter-spacing: 0.05em;
    }

    textarea#prompt {
      flex: 1;
      background: none;
      border: none;
      color: var(--green);
      font-family: var(--font);
      font-size: 13px;
      font-weight: 300;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      resize: none;
      outline: none;
      line-height: 1;
      height: 20px;
      overflow: hidden;
    }
    textarea#prompt::placeholder { color: var(--green-dim); }

    .transmit {
      background: transparent;
      border: 1px solid var(--green);
      color: var(--green);
      font-family: var(--font);
      font-size: 9px;
      font-weight: 600;
      letter-spacing: 0.2em;
      padding: 6px 14px;
      cursor: pointer;
      white-space: nowrap;
      transition: background 0.15s, box-shadow 0.15s;
      text-transform: uppercase;
    }
    .transmit:hover:not(:disabled) {
      background: rgba(0,255,65,0.1);
      box-shadow: 0 0 14px rgba(0,255,65,0.3);
    }
    .transmit:disabled {
      border-color: var(--border);
      color: var(--green-dim);
      cursor: not-allowed;
      box-shadow: none;
      background: transparent;
    }
  </style>
</head>
<body>

<!-- HEADER -->
<header>
  <div class="logo">
    <span class="logo-bracket">[</span>
    GENESIS-165M
    <span class="logo-bracket">]</span>
    <div class="ready-badge">
      <div class="ready-dot" id="status-dot"></div>
      <span id="status-text">READY</span>
    </div>
  </div>
  <div class="chips">
    <div class="chip">ARCH&nbsp;<b>GPT-2</b></div>
    <div class="chip">DATA&nbsp;<b>WIKITEXT-103</b></div>
    <div class="chip">PARAMS&nbsp;<b>165M</b></div>
    <div class="chip">DEVICE&nbsp;<b>AUTO</b></div>
  </div>
</header>

<!-- LAYOUT -->
<div class="layout">

  <!-- SIDEBAR -->
  <div class="sidebar" id="sidebar">
    <div class="sidebar-hdr" onclick="toggleSidebar()">
      <span class="sidebar-title">[ PARAMETERS ]</span>
      <span class="sidebar-arrow" id="sarrow">◀</span>
    </div>
    <div class="sidebar-body">

      <div class="param">
        <div class="param-top">
          <span class="param-name">TEMPERATURE</span>
          <span class="param-val" id="tv">0.80</span>
        </div>
        <input type="range" id="temp" min="0.1" max="2.0" step="0.05" value="0.8"
               oninput="tv.innerText=parseFloat(this.value).toFixed(2)">
        <div class="param-desc">HIGHER = MORE CREATIVE<br>LOWER = DETERMINISTIC</div>
      </div>

      <div class="param">
        <div class="param-top">
          <span class="param-name">TOP-K</span>
          <span class="param-val" id="kv">40</span>
        </div>
        <input type="range" id="topk" min="1" max="200" value="40"
               oninput="kv.innerText=this.value">
        <div class="param-desc">VOCAB CANDIDATES<br>PER STEP</div>
      </div>

      <div class="param">
        <div class="param-top">
          <span class="param-name">TOP-P</span>
          <span class="param-val" id="pv">0.95</span>
        </div>
        <input type="range" id="topp" min="0.1" max="1.0" step="0.01" value="0.95"
               oninput="pv.innerText=parseFloat(this.value).toFixed(2)">
        <div class="param-desc">NUCLEUS SAMPLING<br>PROBABILITY CUTOFF</div>
      </div>

      <div class="param">
        <div class="param-top">
          <span class="param-name">MAX TOKENS</span>
          <span class="param-val" id="tokv">100</span>
        </div>
        <input type="range" id="tokens" min="20" max="500" value="100"
               oninput="tokv.innerText=this.value">
        <div class="param-desc">MAX NEW TOKENS<br>TO GENERATE</div>
      </div>

    </div>
  </div>

  <!-- TERMINAL -->
  <div class="terminal-pane">
    <div class="terminal" id="terminal">

      <div class="boot">
        <div><span class="key">SYSTEM</span><span class="val">GENESIS LANGUAGE MODEL</span></div>
        <div><span class="key">VERSION</span><span class="val">165M PARAMETERS</span></div>
        <div><span class="key">ARCHITECTURE</span><span class="val">GPT-2 TRANSFORMER</span></div>
        <div><span class="key">TRAINING DATA</span><span class="val">WIKITEXT-103-V1</span></div>
        <div><span class="key">TOKENIZER</span><span class="val">GPT-2 BPE — 50,257 VOCAB</span></div>
        <div><span class="key">STATUS</span><span class="oper">OPERATIONAL</span></div>
      </div>

      <div class="ready-prompt">ENTER PROMPT TO BEGIN GENERATION.</div>
      <div class="divider"></div>

    </div>

    <!-- INPUT BAR -->
    <div class="input-bar">
      <div class="input-shell">
        <span class="prefix">&gt;_</span>
        <textarea id="prompt" placeholder="ENTER PROMPT..."
          onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();run()}">
        </textarea>
        <button class="transmit" id="btn" onclick="run()">[ TRANSMIT ]</button>
      </div>
    </div>
  </div>

</div>

<script>
  function esc(s) {
    return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  }

  function setStatus(on) {
    const dot  = document.getElementById('status-dot');
    const txt  = document.getElementById('status-text');
    dot.className = 'ready-dot' + (on ? ' processing' : '');
    txt.innerText = on ? 'PROCESSING' : 'READY';
  }

  function toggleSidebar() {
    const sb = document.getElementById('sidebar');
    const ar = document.getElementById('sarrow');
    sb.classList.toggle('collapsed');
    ar.innerText = sb.classList.contains('collapsed') ? '▶' : '◀';
  }

  function addMsg(role, text, loading) {
    const t = document.getElementById('terminal');
    const d = document.createElement('div');
    d.className = 'msg';
    d.innerHTML =
      `<div class="msg-role ${role}">${role === 'genesis' ? 'GENESIS OUTPUT' : 'USER INPUT'}</div>` +
      `<div class="msg-text ${role === 'genesis' ? 'genesis-text' : 'user-text'}">` +
        (loading ? '<span class="cursor-block"></span>' : esc(text)) +
      `</div>`;
    t.appendChild(d);

    const div = document.createElement('div');
    div.className = 'divider';
    t.appendChild(div);

    t.scrollTop = t.scrollHeight;
    return d.querySelector('.msg-text');
  }

  async function run() {
    const prompt = document.getElementById('prompt').value.trim();
    if (!prompt) return;

    const btn = document.getElementById('btn');
    btn.disabled = true;
    setStatus(true);

    addMsg('user', prompt, false);
    const out = addMsg('genesis', '', true);

    document.getElementById('prompt').value = '';

    try {
      const res  = await fetch('/generate', {
        method:  'POST',
        headers: {'Content-Type': 'application/json'},
        body:    JSON.stringify({
          prompt,
          tokens: +document.getElementById('tokens').value,
          temp:   +document.getElementById('temp').value,
          topk:   +document.getElementById('topk').value,
          topp:   +document.getElementById('topp').value,
        })
      });
      const data = await res.json();
      out.innerHTML = esc(data.output || data.error);
    } catch(e) {
      out.innerHTML = 'CONNECTION ERROR: ' + esc(e.message);
    }

    btn.disabled = false;
    setStatus(false);
    document.getElementById('terminal').scrollTop = 99999;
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
            top_p=float(data.get("topp", 0.95)),
        )
        return jsonify({"output": output})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    print("Open http://localhost:5000 in your browser")
    app.run(debug=False, port=5000)
