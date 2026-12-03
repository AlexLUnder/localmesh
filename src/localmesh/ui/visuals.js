// Visual Telemetry & Mesh Topology SVG Components for LocalMesh v3 UI

function esc(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/**
 * Animated SVG Radial Gauge (VRAM, RAM, CPU, GPU Util)
 */
export function renderRadialGauge({ label, pct, valueText, subText = "", color = "var(--accent)" }) {
  const clamped = Math.max(0, Math.min(100, Number(pct) || 0));
  const r = 28;
  const circ = 2 * Math.PI * r;
  const offset = circ * (1 - clamped / 100);
  return `
    <div class="gauge-card">
      <svg class="gauge-svg" viewBox="0 0 72 72" aria-label="${esc(label)}">
        <circle class="gauge-track" cx="36" cy="36" r="${r}" />
        <circle class="gauge-fill" cx="36" cy="36" r="${r}"
          style="stroke:${color};stroke-dasharray:${circ.toFixed(1)};stroke-dashoffset:${offset.toFixed(1)};" />
        <text x="36" y="39" text-anchor="middle" class="gauge-pct">${Math.round(clamped)}%</text>
      </svg>
      <div class="gauge-meta">
        <div class="gauge-label">${esc(label)}</div>
        <div class="gauge-val">${esc(valueText)}</div>
        ${subText ? `<div class="gauge-sub">${esc(subText)}</div>` : ""}
      </div>
    </div>
  `;
}

/**
 * Live Throughput Sparkline SVG (tokens/sec history)
 */
export function renderSparkline(samples) {
  const data = samples && samples.length ? samples.slice(-18) : [0];
  const maxVal = Math.max(20, ...data);
  const w = 240;
  const h = 54;
  const pad = 6;
  const step = data.length > 1 ? (w - pad * 2) / (data.length - 1) : 0;

  const points = data.map((v, i) => {
    const x = pad + i * step;
    const y = h - pad - ((v / maxVal) * (h - pad * 2));
    return [x, y];
  });

  const linePath = points.map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
  const areaPath =
    points.length > 1
      ? `${linePath} L${points[points.length - 1][0].toFixed(1)},${h - pad} L${points[0][0].toFixed(1)},${h - pad} Z`
      : "";
  const latest = data[data.length - 1] || 0;

  return `
    <div class="spark-card">
      <div class="spark-head">
        <span class="gauge-label">Live Throughput</span>
        <span class="spark-val">${latest.toFixed(1)} <small>tok/s</small></span>
      </div>
      <svg class="spark-svg" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
        <defs>
          <linearGradient id="sparkGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#10b981" stop-opacity="0.38"/>
            <stop offset="100%" stop-color="#10b981" stop-opacity="0.0"/>
          </linearGradient>
        </defs>
        ${areaPath ? `<path d="${areaPath}" fill="url(#sparkGrad)" />` : ""}
        <path d="${linePath}" fill="none" stroke="var(--accent)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" />
        ${points.length ? `<circle cx="${points[points.length - 1][0].toFixed(1)}" cy="${points[points.length - 1][1].toFixed(1)}" r="3.5" fill="var(--accent)" />` : ""}
      </svg>
    </div>
  `;
}

/**
 * Interactive Animated Mesh Topology SVG Graph
 */
export function renderMeshTopology(localTitle, peers) {
  const list = peers || [];
  const w = 520;
  const h = Math.max(138, 66 + Math.max(1, list.length) * 44);
  const lx = 96;
  const ly = h / 2;

  let linesSvg = "";
  let peersSvg = "";

  if (!list.length) {
    linesSvg = `<line x1="${lx + 58}" y1="${ly}" x2="${w - 138}" y2="${ly}" class="topo-line offline" />`;
    peersSvg = `
      <g transform="translate(${w - 138}, ${ly - 22})">
        <rect width="122" height="44" rx="12" class="topo-node muted" />
        <text x="61" y="20" text-anchor="middle" class="topo-title">No Peer Linked</text>
        <text x="61" y="34" text-anchor="middle" class="topo-sub">Scan LAN or Add URL</text>
      </g>
    `;
  } else {
    const gap = h / (list.length + 1);
    list.forEach((p, idx) => {
      const py = gap * (idx + 1);
      const px = w - 150;
      const cls = p.online ? "online" : "offline";
      const midX = (lx + 58 + px) / 2;
      linesSvg += `
        <path d="M${lx + 58},${ly} C${midX},${ly} ${midX},${py} ${px},${py}" class="topo-line ${cls}" />
        ${p.online ? `<text x="${midX}" y="${(ly + py) / 2 - 5}" text-anchor="middle" class="topo-lat">${esc(Number(p.latency_ms) || 0)} ms</text>` : ""}
      `;
      const sub = p.online
        ? (p.loaded_roles && p.loaded_roles.length ? `warm: ${p.loaded_roles[0]}` : `jobs: ${p.active_jobs ?? 0}`)
        : "offline";
      peersSvg += `
        <g transform="translate(${px}, ${py - 22})">
          <rect width="136" height="44" rx="12" class="topo-node ${cls}" />
          <circle cx="14" cy="22" r="4.5" fill="${p.online ? "var(--ok)" : "var(--err)"}" />
          <text x="26" y="19" class="topo-title">${esc(p.name.slice(0, 14))}</text>
          <text x="26" y="34" class="topo-sub">${esc(sub)}</text>
        </g>
      `;
    });
  }

  return `
    <div class="topo-wrap">
      <svg viewBox="0 0 ${w} ${h}" class="topo-svg" role="img" aria-label="LocalMesh Network Topology">
        ${linesSvg}
        <g transform="translate(14, ${ly - 26})">
          <rect width="140" height="52" rx="14" class="topo-node local" />
          <circle cx="16" cy="26" r="5" fill="var(--accent)" />
          <text x="28" y="23" class="topo-title">This Device</text>
          <text x="28" y="39" class="topo-sub">${esc(localTitle.slice(0, 18))}</text>
        </g>
        ${peersSvg}
      </svg>
    </div>
  `;
}
