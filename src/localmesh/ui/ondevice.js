// Optional WebGPU On-Device LLM Engine (Offline Mobile / Browser Fallback via WebLLM)
// Zero external network requests unless the user explicitly enables On-Device mode.

export const ONDEVICE_MODELS = [
  {
    id: "Qwen2.5-1.5B-Instruct-q4f16_1-MLC",
    label: "Qwen 2.5 1.5B (Balanced · ~950 MB)",
  },
  {
    id: "Qwen2.5-0.5B-Instruct-q4f16_1-MLC",
    label: "Qwen 2.5 0.5B (Ultra-Fast · ~400 MB)",
  },
  {
    id: "Llama-3.2-1B-Instruct-q4f16_1-MLC",
    label: "Llama 3.2 1B (Compact · ~700 MB)",
  },
];

export class OnDeviceEngine {
  constructor() {
    this.engine = null;
    this.loadedModelId = null;
    this.loading = false;
  }

  static isSupported() {
    return typeof navigator !== "undefined" && Boolean(navigator.gpu);
  }

  isReady() {
    return Boolean(this.engine && this.loadedModelId);
  }

  async load(modelId, onProgress) {
    if (!OnDeviceEngine.isSupported()) {
      throw new Error("WebGPU is not supported in this browser. Use Chrome on Android/Desktop or Safari 26+.");
    }
    if (this.engine && this.loadedModelId === modelId) {
      return modelId;
    }
    if (this.loading) {
      throw new Error("An on-device model is already loading.");
    }
    this.loading = true;
    try {
      if (this.engine) {
        await this.unload();
      }
      if (onProgress) onProgress({ pct: 2, text: "Loading WebGPU runtime..." });
      const webllm = await import("https://esm.run/@mlc-ai/web-llm");
      this.engine = await webllm.CreateMLCEngine(modelId, {
        initProgressCallback: (report) => {
          const pct = Math.max(0, Math.min(100, Math.round((report.progress || 0) * 100)));
          if (onProgress) onProgress({ pct, text: report.text || `Loading ${pct}%` });
        },
      });
      this.loadedModelId = modelId;
      return modelId;
    } finally {
      this.loading = false;
    }
  }

  async generateStream(messages, { onToken, maxTokens = 1024, temperature = 0.3 } = {}) {
    if (!this.engine) {
      throw new Error("On-device WebGPU model is not loaded yet.");
    }
    const t0 = performance.now();
    let fullText = "";
    let tokenCount = 0;

    const stream = await this.engine.chat.completions.create({
      messages,
      stream: true,
      max_tokens: maxTokens,
      temperature,
    });

    for await (const chunk of stream) {
      const delta = chunk.choices?.[0]?.delta?.content || "";
      if (delta) {
        fullText += delta;
        tokenCount += 1;
        if (onToken) onToken(delta);
      }
    }

    const elapsedMs = Math.max(1, performance.now() - t0);
    const tps = Math.round((tokenCount / (elapsedMs / 1000)) * 10) / 10;
    return {
      content: fullText,
      model_id: this.loadedModelId,
      tokens_per_second: tps,
      total_time_ms: elapsedMs,
    };
  }

  async unload() {
    try {
      if (this.engine && typeof this.engine.unload === "function") {
        await this.engine.unload();
      }
    } catch (_) {}
    this.engine = null;
    this.loadedModelId = null;
  }
}
