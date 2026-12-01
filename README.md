# LocalMesh

**Hardware-aware multi-specialist orchestrator for local open-weight AI models.**

LocalMesh makes fast, practical local AI accessible on everyday consumer hardware—from 8 GB mini-PCs, laptops, and Apple Silicon Macs to NVIDIA/AMD/Intel GPU workstations—by automatically profiling your system, hot-swapping specialized models within a safe RAM/VRAM budget, executing Python data analysis and charts locally in a sandbox, and seamlessly pooling multiple devices over LAN or Tailscale.

---

## Key Features

- **Automatic Hardware Profiling (`Tier 0 / 1 / 2`)**: Detects CPU, RAM, NVIDIA CUDA, Apple Silicon Metal, and AMD/Intel Vulkan GPUs, automatically scaling `ContextBudget` (`compact` / `auto` / `extended`), `ctx_size` clamping, KV-cache quantization (`q4_0` / `q8_0`), hybrid GPU+CPU offload, and same-family **Speculative Decoding**.
- **Multi-Specialist Pipeline + Agentic MCP Loop**: Orchestrates focused roles (`router`, `reasoner`, `coder`, `writer`, `summarizer`, `vision`) with compact `HandoffPacket` context passing, direct single-step `writer` pass-through, short follow-up routing context, collapsible `<think>` reasoning blocks (**Fast / Deep** mode), and autonomous `<mcp_call>` tool execution.
- **Deterministic Data & Visual Sandbox**: CSV Top-3 stats pre-processor, PDF/Excel parsing, isolated Python AST sandbox with 1-retry self-healing, automatic `matplotlib` PNG/SVG chart capture, live HTML5 interactive mini-apps, and client-side `1024 px` Retina image auto-resize for Vision.
- **Persistent Local Knowledge Base (Zero-VRAM Folder RAG)**: Index entire local folders of Markdown, PDF, Excel, CSV, and code into SQLite FTS5 (`bm25`) via `localmesh kb-add <folder>` and toggle **📚 KB** in chat.
- **Consumer Web UI + Right-Side Artifacts Canvas**: Dark/Light glassmorphic UI with Work Profiles, live streaming, `⏹ Stop` cancel, `✎ Edit`, `↻ Regenerate`, `📋 Copy`, `⬇ Export` Markdown, `Ctrl+V`/`Cmd+V` screenshot paste, opt-in **🌐 Web** search (offline by default), SQLite history, and Mobile Drawer.
- **Smart Mesh v2 (Tailscale + LAN + External Engines)**: Warm-model affinity (`0s` swap), workload/burst-aware scheduling, parallel `invoke_parallel()` fan-out, UDP LAN auto-discovery + 6-digit PIN pairing, and support for heterogeneous **Ollama / LM Studio / vLLM / NVIDIA PAIR** peers with automatic local fallback.
- **Universal Ecosystem APIs**: Drop-in **OpenAI** (`/v1/chat/completions`), **Anthropic Messages** (`/v1/messages` + `x-api-key`), and **MCP (Model Context Protocol)** both as **MCP Server** (`localmesh mcp` stdio & `POST /mcp` Streamable HTTP) and **MCP Client** (`config/mcp.yaml`).

---

## Quickstart

### One-Command Install

**Linux / macOS / Omarchy (Arch Linux):**
```bash
git clone <YOUR_REPO_URL> localmesh && cd localmesh && bash scripts/install.sh
```

**Windows (PowerShell):**
```powershell
git clone <YOUR_REPO_URL> localmesh; cd localmesh; .\scripts\install.ps1
```

### Pull Engine & Models, Then Launch

```bash
# 1. Inspect hardware and recommended specialist lineup
.venv/bin/localmesh doctor

# 2. Download llama-server and recommended GGUF models (add --roles vision for multimodal)
.venv/bin/localmesh pull

# 3. Launch in 1-click desktop mode (starts server and opens browser automatically)
.venv/bin/localmesh app --real
```

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `localmesh app [--real] [--peer URL]` | 1-click desktop launcher (binds free port & opens Web UI) |
| `localmesh serve [--real] [--host 0.0.0.0] [--port 8000] [--peer URL] [--token SECRET]` | Start Web UI, OpenAI, Anthropic `/v1/messages`, and `/mcp` server |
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
localmesh serve --real --tier 1 --speculative --host 0.0.0.0 --port 8000

# On lightweight edge node (Mac / mini-PC / laptop):
localmesh app --real --tier 0 --peer http://<GPU_NODE_TAILSCALE_IP>:8000
```
You can also discover LAN peers with **🔍 Scan LAN** or add external **Ollama / LM Studio / NVIDIA PAIR** peers in [`config/mesh.yaml`](config/mesh.yaml).

### Always-On Service on Omarchy / Linux (`systemd`)
```bash
LOCALMESH_PEER="http://<GPU_NODE_TAILSCALE_IP>:8000" bash scripts/install_systemd.sh
```

### Docker
```bash
docker compose up -d --build
```

### MCP Server in Claude Desktop / Cursor / VS Code
```json
{
  "mcpServers": {
    "localmesh": {
      "command": "/path/to/localmesh/.venv/bin/localmesh",
      "args": ["mcp", "--real", "--peer", "http://<GPU_NODE_TAILSCALE_IP>:8000"]
    }
  }
}
```

---

## Development & Testing

```bash
pip install -e ".[dev,data]"
pytest -v
node --check src/localmesh/ui/canvas.js && node --check src/localmesh/ui/app.js
```

## License

Released under the [MIT License](LICENSE).
