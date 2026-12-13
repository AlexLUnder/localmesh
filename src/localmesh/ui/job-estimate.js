// How long a media job usually takes (D12), in the words the chat cards and the hub show. Pure text: no DOM, so it
// can be checked outside a browser (tests/test_job_estimates.py runs it with node).
import { t } from "/assets/i18n.js";

/** A bound of an estimate as the server rounded it: "45 s", "2 min" (whole minutes from 1 min up). */
function estimateBound(s) {
  return s >= 60 && s % 60 === 0 ? { n: s / 60, unit: "min" } : { n: s, unit: "s" };
}

/** "2–3 min", "40–55 s", "50 s – 2 min", "under 5 s": the interval of an estimate in the units it was rounded to (a
 * number never wraps away from its unit on a narrow screen). A low bound of 0 is not "0–5 s" but "under 5 s". */
export function estimateRange(e) {
  const lo = estimateBound(e.low_s), hi = estimateBound(e.high_s);
  const nb = " ", dash = "⁠–⁠"; // no break inside "2–3 min"
  if (e.low_s <= 0) return `${t("under")}${nb}${hi.n}${nb}${hi.unit}`;
  if (e.low_s === e.high_s) return `${hi.n}${nb}${hi.unit}`;
  return lo.unit === hi.unit ? `${lo.n}${dash}${hi.n}${nb}${hi.unit}` : `${lo.n}${nb}${lo.unit} – ${hi.n}${nb}${hi.unit}`;
}

/** Whether a job has not started its own work yet: waiting for the GPU, writing its lyrics or prompt, or being sent
 * to another node. */
export function stillWaiting(job) {
  return ["queued", "writing", "pending"].includes(job?.status) || ["queue", "prompt", "forward"].includes(job?.phase);
}

/** " · Usually 2–3 min" while a job is queued or running and this node has timed at least 5 comparable jobs (the
 * server sends no estimate otherwise: never a made-up number). An estimate that could not add the jobs ahead
 * (covers "render") says "once it starts" while the job still waits: the wait is not in the number. Words, not a
 * colour: read by screen readers too. */
export function estimateNote(job) {
  const e = job?.estimate;
  if (!e || !Number.isFinite(e.low_s) || !Number.isFinite(e.high_s)) return "";
  const when = e.covers !== "queue" && stillWaiting(job) ? ` ${t("once it starts")}` : "";
  return ` · ${t("Usually")} ${estimateRange(e)}${when}`;
}
