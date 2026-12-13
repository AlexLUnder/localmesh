// Dictation on the server (Whisper in Speaches), split out of app.js; app.js binds the page helpers it uses.
import { apiFetch } from "/assets/api.js";
import { currentLang, t } from "/assets/i18n.js";
import { icon } from "/assets/icons.js";

let app = {};
/** { media, showToast } from app.js: media is the live object filled by GET /api/media. */
export function bindDictation(helpers) {
  app = helpers;
}
const micBtn = document.getElementById("micBtn");
const promptInput = document.getElementById("promptInput");
// Dictation on the server (Whisper in Speaches): the audio never leaves the user's machines, unlike the
// browser's own speech recognition, which on Chrome sends it to Google.
let recorder = null;
async function toggleServerDictation() {
  if (recorder && recorder.state === "recording") {
    recorder.stop();
    return;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (_) {
    app.showToast(t("Microphone not available (the page needs HTTPS and permission)"));
    return;
  }
  const chunks = [];
  recorder = new MediaRecorder(stream);
  recorder.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };
  recorder.onstart = () => {
    micBtn.classList.add("mic-active");
    micBtn.innerHTML = icon("stop", 15);
  };
  recorder.onstop = async () => {
    stream.getTracks().forEach((tr) => tr.stop());
    micBtn.classList.remove("mic-active");
    micBtn.innerHTML = icon("loader", 15);
    try {
      const type = recorder.mimeType || "audio/webm";
      const blob = new Blob(chunks, { type });
      const form = new FormData();
      form.append("file", blob, type.includes("mp4") ? "voice.m4a" : type.includes("ogg") ? "voice.ogg" : "voice.webm");
      form.append("language", (currentLang() || "en").slice(0, 2));
      const res = await apiFetch("/v1/audio/transcriptions", { method: "POST", body: form });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const text = ((await res.json()).text || "").trim();
      if (text) {
        promptInput.value = (promptInput.value ? promptInput.value + " " : "") + text;
        promptInput.dispatchEvent(new Event("input"));
        promptInput.focus();
      }
    } catch (err) {
      app.showToast(t("Dictation failed:") + " " + (err.message || err));
    } finally {
      micBtn.innerHTML = icon("mic", 16);
    }
  };
  recorder.start();
}

// The browser's own recognition is used only when the person chose it, knowing it may send the audio to an
// external service (Chrome sends it to Google). Default: off. The choice is kept on this device.
const BROWSER_DICTATION_KEY = "lm_browser_dictation";
export function browserDictationAllowed() {
  try {
    return localStorage.getItem(BROWSER_DICTATION_KEY) === "1";
  } catch (_) {
    return false;
  }
}
/** Gives (true) or withdraws (false) the consent; withdrawn, the next dictation asks again. */
export function setBrowserDictationAllowed(on) {
  try {
    if (on) localStorage.setItem(BROWSER_DICTATION_KEY, "1");
    else localStorage.removeItem(BROWSER_DICTATION_KEY);
  } catch (_) {}
  const box = document.getElementById("browserDictationToggle");
  if (box) box.checked = browserDictationAllowed();
}

if (micBtn) {
  let recognition = null;
  let listening = false;
  micBtn.addEventListener("click", () => {
    if (app.media.speech && navigator.mediaDevices && window.MediaRecorder) {
      toggleServerDictation();
      return;
    }
    if (listening && recognition) {
      recognition.stop();
      return;
    }
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) {
      app.showToast(t("Local dictation is not available on this node (no speech server)."));
      return;
    }
    if (!browserDictationAllowed()) {
      const ok = window.confirm(t("Local dictation is not available on this node (no speech server). Use this browser's speech recognition instead? It may send your voice to an external service (for example Google)."));
      if (!ok) {
        app.showToast(t("Dictation off: nothing was recorded."));
        return;
      }
      setBrowserDictationAllowed(true);
    }
    app.showToast(t("Browser dictation: your voice may go to an external service."));
    recognition = new SR();
    recognition.interimResults = false;
    recognition.continuous = false;
    recognition.lang = navigator.language || "en-US";
    recognition.onstart = () => {
      listening = true;
      micBtn.classList.add("mic-active");
      micBtn.innerHTML = icon("stop", 15);
    };
    recognition.onresult = (ev) => {
      const transcript = ev.results?.[0]?.[0]?.transcript || "";
      if (transcript) {
        promptInput.value = (promptInput.value ? promptInput.value + " " : "") + transcript;
        promptInput.focus();
      }
    };
    recognition.onerror = () => app.showToast(t("Voice dictation interrupted"));
    recognition.onend = () => {
      listening = false;
      micBtn.classList.remove("mic-active");
      micBtn.innerHTML = icon("mic", 16);
    };
    recognition.start();
  });
}

