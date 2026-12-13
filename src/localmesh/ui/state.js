// The page's shared state, in one place: the open chat, its attachments and transcript, the answer being
// written, the system snapshot. app.js and the modules it binds read and write it here instead of each keeping
// a copy (or receiving getters), so a module that moves out of app.js can import it directly.
export const state = {
  /** the open chat */
  sessionId: "sess-" + Math.random().toString(36).slice(2, 10),
  /** the open chat's own model (#149): an id from /api/system chat_models, null for Auto (a new chat) */
  chatModelPref: null,
  /** the chat models this node offers (/api/system chat_models): [{id, name, node, tenant, vision, default}] */
  chatModels: [],
  /** the chat whose answer is being written (null when none) */
  activeRunSid: null,
  /** files attached to the open chat: [{name, size}] */
  attachedFiles: [],
  /** the chat list as last loaded */
  allSessions: [],
  /** the open chat's messages: [{role, content}] (export, follow-ups, on-device mode) */
  chatTranscript: [],
  /** memory budget of this node, GB (from /api/system) */
  budgetGb: 4.0,
  /** aborts the streaming request of the answer being written */
  currentRunAbort: null,
  /** a newer answer replaced the one being streamed */
  sseSuperseded: false,
  /** the chat whose attachment upload is in progress */
  activeAttachSid: null,
  /** the last /api/system answer */
  lastSystemData: null,
  /** recent tokens-per-second samples (the speed sparkline) */
  tpsHistory: [],
  /** the feed follows new text until the person scrolls up */
  autoScrollEnabled: true,
};
