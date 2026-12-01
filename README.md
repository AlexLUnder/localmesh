# LocalMesh

**Hardware-aware multi-specialist orchestrator for local open-weight AI models.**

LocalMesh makes fast, practical local AI accessible on everyday consumer hardware—from 8 GB mini-PCs and laptops up to dedicated GPU workstations—by automatically profiling your system, hot-swapping compact specialist models within a safe RAM/VRAM budget, executing Python data analysis and charts locally in a sandbox, and optionally offloading heavy specialists to a stronger machine on your Tailscale or LAN Mesh.

---

## Key Features

- **Automatic Hardware Profiling (`Tier 0 / 1 / 2`)**: Detects CPU, RAM, Apple Silicon unified memory, and NVIDIA VRAM, calculating a safe memory budget (`TIER_0_ULTRALIGHT`, `TIER_1_CONSUMER`, `TIER_2_PROSUMER`) with dynamic `ContextBudget` scaling (`compact`, `auto`, `extended`).
- **LRU Model Pool & Hot-Swapping**: Loads and unloads GGUF models via `llama-server` (`llama.cpp`) within your RAM/VRAM ceiling, with automatic KV-cache quantization (`q4_0` / `q8_0`), adaptive context sizing, hybrid GPU+CPU layer offloading, and optional same-family **Speculative Decoding** (`--speculative`).
- **Multi-Specialist Collaboration + Context Handoff**: Routes requests across focused roles (`router`, `reasoner`, `coder`, `writer`, `summarizer`) passing compact structured `HandoffPacket` state instead of bloated raw transcripts.
- **Zero-Touch Engine & GGUF Setup (`localmesh pull`)**: Automatically installs the appropriate `llama-server` release binary (CUDA/Vulkan/CPU) and downloads recommended GGUF weights from Hugging Face atomically.
- **Sandboxed Python Execution & Chart Capture**: Runs Coder-generated Python scripts on attached CSV/Excel/PDF files in an isolated temporary directory with AST safety checks, 1-retry self-healing on errors, and automatic `matplotlib` PNG/SVG chart capture.
- **Consumer Web UI + Right-Side Artifacts Canvas**: Dark/Light glassmorphic interface featuring Work Profiles (`Auto`, `Data Analyst`, `Developer`, `Writer`), live streaming responses, interactive HTML mini-app previews (`iframe` sandbox), searchable CSV tables, GFM Markdown tables, SQLite session history, and one-click VRAM unload.
- **Tailscale / LAN Multi-Node Mesh**: Offload heavy specialist steps (`reasoner`, `coder`) from lightweight edge devices to a GPU peer (`--peer http://100.x.y.z:8000`) with sub-second health probing and seamless automatic fallback to local models when offline.
- **Reproducible Benchmarking (`bench` / `compare`)**: Evaluates throughput (`tok/s`), swap latency, peak memory, AST syntax validity, and repetition loops, exporting JSON & Markdown comparison reports.

---

## Quickstart

### One-Command Install

**Linux / macOS:**
```bash
git clone <YOUR_REPO_URL> localmesh && cd localmesh && bash scripts/install.sh
```

**Windows (PowerShell):**
```powershell
git clone <YOUR_REPO_URL> localmesh; cd localmesh; .\scripts\install.ps1
```

### Manual Installation

Requires **Python 3.11+**.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[data]"         # Includes pypdf, openpyxl, and matplotlib
```

### Pull Engine & Models, Then Launch

```bash
# 1. Inspect hardware and recommended specialist lineup
localmesh doctor

# 2. Download llama-server and recommended GGUF models for your Tier
localmesh pull

# 3. Start the Consumer Web UI and OpenAI-compatible API server
localmesh serve --real --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `localmesh doctor [--tier 0\|1\|2]` | Inspect hardware, memory budget, and recommended models |
| `localmesh pull [--tier 0\|1\|2] [--roles coder,writer]` | Install `llama-server` and download GGUF models from Hugging Face |
| `localmesh status` | Show local status of `llama-server` and downloaded GGUF files |
| `localmesh run "<prompt>" [--real] [--speculative]` | Run a single prompt through the specialist pipeline in CLI |
| `localmesh serve [--real] [--host 0.0.0.0] [--port 8000] [--peer URL] [--token SECRET]` | Start Web UI (`/`) and OpenAI-compatible API (`/v1/chat/completions`) |
| `localmesh mesh-status [--peer URL \| --config mesh.yaml]` | Probe online status and latency of Tailscale/LAN Mesh peers |
| `localmesh bench [--real] [--tier 0\|1\|2] [--out benchmarks]` | Run reproducible benchmark suite and save JSON + Markdown reports |
| `localmesh compare baseline.json candidate.json` | Compare throughput, swap overhead, memory, and quality across two runs |

---

## Tailscale / LAN Multi-Node Mesh

LocalMesh lets a lightweight machine (e.g., an 8 GB mini-PC or laptop) run fast local routing/writing while delegating heavy `reasoner` or `coder` steps to a GPU node over your private Tailscale network:

1. **On the GPU node** (listening on Tailscale/LAN with optional auth):
   ```bash
   localmesh serve --real --tier 2 --speculative --host 0.0.0.0 --port 8000
   ```
   *(If you bind `0.0.0.0` on a shared LAN, protect API routes with `--token YOUR_SECRET` or `LOCALMESH_TOKEN`.)*

2. **On the lightweight edge node**:
   ```bash
   localmesh mesh-status --peer http://100.x.y.z:8000
   localmesh serve --real --peer http://100.x.y.z:8000 --host 127.0.0.1 --port 8000
   ```
   You can also configure persistent peers in [`config/mesh.yaml`](config/mesh.yaml) and pass `--mesh-config config/mesh.yaml`. If the remote peer goes offline, LocalMesh automatically falls back to your local Tier models.

---

## Security & Privacy

- **100% Local Data**: Uploaded CSV, Excel, PDF, and code files are processed locally and stored under `~/.localmesh/` (`sessions.db` and `uploads/`).
- **Isolated Python Sandbox**: Coder-generated scripts run in an isolated temporary directory with AST validation blocking network (`socket`, `urllib`, `requests`, `httpx`), shell (`subprocess`, `os.system`), and dynamic code execution primitives.
- **Optional Bearer Auth**: Pass `--token <secret>` (or set `LOCALMESH_TOKEN`) when exposing the server beyond `127.0.0.1` to require `Authorization: Bearer <secret>` or `X-LocalMesh-Token` on all `/api/*` and `/v1/*` endpoints.

---

## Development & Testing

```bash
pip install -e ".[dev,data]"
pytest -v
```

Syntax-check Web UI modules with Node:
```bash
node --check src/localmesh/ui/canvas.js
node --check src/localmesh/ui/app.js
```

---

## License

Released under the [MIT License](LICENSE).
