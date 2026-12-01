# LocalMesh

**Hardware-aware multi-specialist orchestrator for local open-weight AI models.**

LocalMesh brings fast, private, frontier-grade local AI to everyday hardware — from 8 GB laptops and Apple Silicon Macs to 24 GB+ NVIDIA/AMD/Intel workstations and phones via Tailscale — with an **Obsidian + Emerald** workspace, **Casual | Pro** modes, **installable Mobile PWA**, **Zero-Copy Ollama/LM Studio model import**, and **Smart Mesh v2**.

---

## Highlights (v0.3.0)

- **Modern UI v3 + Casual | Pro Mode**: Crisp offline Lucide-style vector SVG icons, animated **SVG Radial Gauges** (CPU, RAM, VRAM, GPU Compute), **Live Throughput (`tok/s`) Sparkline**, **Animated Mesh Topology Graph**, and 1-click **Casual** (clean everyday chat) vs **Pro** (telemetry, Deep Think, KB, Pipeline Override) switch.
- **Installable Mobile PWA**: Full-screen iOS & Android app experience over Tailscale/LAN with native bottom navigation (`Chat`, `Canvas`, `Mesh`, `System`), safe-area insets, and offline shell caching.
- **2026 Quality-First Model Lineup (`Tier 0 / 1 / 2`)**:
  - **Tier 0 (Ultra-Light `≤ 4 GB`)**: Qwen 3.5 4B (Coder/Reasoner/Vision) + Gemma 4 E2B (Writer)
  - **Tier 1 (Consumer `~8 GB`)**: Qwen 3.5 9B (Coder/Reasoner) + Gemma 4 E4B (Writer/Vision)
  - **Tier 2 (Prosumer `18–24+ GB`)**: **Qwen 3.8 27B** (`UD-Q4_K_M`, Coder/Reasoner/Vision) + **Gemma 4 26B-A4B MoE** (Writer)
- **Zero-Copy Local GGUF Import (`Import Local`)**: Automatically detects existing models in **Ollama**, **LM Studio**, and **HuggingFace cache** and links them via hardlink/pointer (**0 GB extra disk space**).
- **Disk Storage Manager & 1-Click Engine Updater**: View disk usage, delete individual models, **Clean Unused** legacy GGUFs in 1 click, and update `llama.cpp` directly from the Control Center.
- **1-Click Connect Apps & IDEs**: Built-in copyable configs for **Claude Code** (`/v1/messages`), **Cline / Continue / Cursor** (`/v1/chat/completions`), **MCP Server** (`localmesh mcp` & `POST /mcp`), and **Mobile PWA**.
- **Desktop System Tray (`localmesh tray`)**: Run quietly in the Windows/macOS/Linux system tray with instant open and VRAM unload controls.
- **Smart Mesh v2 + Deterministic Sandbox + Folder RAG**: Warm-model affinity (`0s` swap), UDP LAN discovery + 6-digit PIN pairing, heterogeneous Ollama/LM Studio/NVIDIA PAIR peers, Python AST/matplotlib sandbox, interactive HTML5 Canvas, Vision auto-resize, opt-in Web Search, and SQLite FTS5 Knowledge Base.

---

## Quickstart

### One-Command Install

**Linux / macOS / Arch (Omarchy):**
```bash
git clone https://github.com/AlexLUnder/localmesh.git && cd localmesh && bash scripts/install.sh
```

**Windows (PowerShell):**
```powershell
git clone https://github.com/AlexLUnder/localmesh.git; cd localmesh; .\scripts\install.ps1
```

### Import Existing Models (0 GB Extra) or Download, Then Launch

```bash
# 1. Reuse existing Ollama / LM Studio / HuggingFace GGUFs instantly (0 GB extra!)
.venv/bin/localmesh import-local

# 2. Or download llama-server and recommended Tier models
.venv/bin/localmesh pull

# 3. Launch in 1-click desktop mode (or `localmesh tray` for System Tray)
.venv/bin/localmesh app --real
```

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `localmesh app [--real] [--peer URL]` | 1-click desktop launcher (binds free port & opens Web UI) |
| `localmesh tray [--real] [--host 0.0.0.0]` | Launch in Windows/macOS/Linux System Tray (`pip install -e ".[tray]"`) |
| `localmesh serve [--real] [--host 0.0.0.0] [--port 8000] [--peer URL] [--token SECRET]` | Start Web UI, Mobile PWA, OpenAI, Anthropic `/v1/messages`, and `/mcp` |
| `localmesh import-local` | Zero-copy link existing GGUFs from Ollama, LM Studio, and HF cache |
| `localmesh doctor [--tier 0\|1\|2]` | Inspect CPU/RAM/GPU (NVIDIA, Apple, AMD/Intel Vulkan) and recommended models |
| `localmesh pull [--tier 0\|1\|2] [--roles coder,writer,vision]` | Install `llama-server` and download GGUF + `mmproj` weights |
| `localmesh status` | Show local status of `llama-server` and downloaded GGUF files |
| `localmesh mesh-status [--peer URL \| --config mesh.yaml]` | Probe online status, latency, and backend of Tailscale/LAN peers |
| `localmesh mcp [--real] [--peer URL]` | Run LocalMesh as a stdio MCP Server for Claude Desktop, Cursor, or VS Code |
| `localmesh kb-add <folder>` / `localmesh kb-search "<query>"` | Index local folders into SQLite FTS5 Knowledge Base and search via BM25 |
| `localmesh bench [--real]` / `localmesh compare a.json b.json` | Run reproducible benchmarks and compare models/tiers |

---

## Multi-Node Mesh, Always-On Linux (`systemd`), and Docker

### Tailscale / LAN Mesh
```bash
# On GPU node:
localmesh serve --real --speculative --host 0.0.0.0 --port 8000

# On lightweight edge node (Mac / mini-PC / laptop):
localmesh app --real --tier 0 --peer http://<GPU_NODE_TAILSCALE_IP>:8000
```
Open `http://<GPU_NODE_TAILSCALE_IP>:8000` on your phone (iOS Safari / Android Chrome) and tap **Add to Home Screen** to install the Mobile PWA.

### Always-On Service on Linux (`systemd`)
```bash
LOCALMESH_PEER="http://<GPU_NODE_TAILSCALE_IP>:8000" bash scripts/install_systemd.sh
```

### Docker
```bash
docker compose up -d --build
```

---

## Development & Testing

```bash
pip install -e ".[dev,data,tray]"
pytest -v
node --check src/localmesh/ui/icons.js && node --check src/localmesh/ui/visuals.js && node --check src/localmesh/ui/canvas.js && node --check src/localmesh/ui/app.js
```

## License

Released under the [MIT License](LICENSE).
