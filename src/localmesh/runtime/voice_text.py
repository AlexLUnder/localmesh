"""Text for a spoken answer: cut a token stream into sentences as they are written, and clean them for a voice."""

from __future__ import annotations

import re
from typing import Optional

#: a sentence is spoken as soon as it ends; shorter pieces wait for the next one (so "Sì." joins what follows)
MIN_SENTENCE_CHARS = 18
#: a sentence that never ends (a list, a run-on) is cut at a comma or a space after this many characters
MAX_SENTENCE_CHARS = 240

_END_RE = re.compile(r"([.!?…]+[\"')\]»”]*)(\s+|$)")
_ABBREV_RE = re.compile(r"(?:\b(?:sig|sigg|dott|dr|prof|ing|avv|es|ecc|etc|mr|mrs|ms|vs|no|nr|art|pag|tel|st)|\b[A-Za-z]|\d)\.$", re.I)
#: expressions a face can show; the voice mode asks the model to put one before a sentence when its tone changes
EMOTIONS = ("neutral", "happy", "surprised", "sad", "thinking", "angry")
_EMOTION_RE = re.compile(r"\[\s*(" + "|".join(EMOTIONS) + r")\s*\]", re.I)
_EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF‍️]")


def speakable(text: str) -> str:
    """What a voice should say: no code blocks, markdown marks, links, emoji or stage directions."""
    t = re.sub(r"```.*?(```|$)", " ", text, flags=re.S)  # code is shown in the chat, not read
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", t)  # images
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)  # links: keep the label
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"`([^`]*)`", r"\1", t)
    t = re.sub(r"^\s{0,3}(#{1,6}|[-*•]|\d+[.)])\s+", "", t, flags=re.M)  # headings and list marks
    t = re.sub(r"[*_~#>|]+", "", t)
    t = re.sub(r"\[[^\]]{0,24}\]", " ", t)  # tags such as [happy]
    t = _EMOJI_RE.sub("", t)
    return re.sub(r"\s+", " ", t).strip()


def emotion_of(raw: str) -> Optional[str]:
    """The first expression tag in a piece of answer ("[happy] Che bello!" -> "happy"), or None."""
    m = _EMOTION_RE.search(raw)
    return m.group(1).lower() if m else None


def strip_emotions(text: str) -> str:
    """The answer without expression tags (what the chat saves and shows)."""
    return re.sub(r"[ \t]{2,}", " ", _EMOTION_RE.sub("", text)).strip()


class SentenceStream:
    """Feed tokens, get complete sentences back in order. Text inside a ``` code block is never split or spoken."""

    def __init__(self) -> None:
        self._buf = ""
        #: the raw text of each sentence last returned (with its tags), in the same order
        self.raw: list[str] = []

    def _take(self, final: bool) -> list[str]:
        out: list[str] = []
        self.raw = []
        while True:
            buf = self._buf
            if buf.count("```") % 2 == 1 and not final:
                break  # inside a code block: wait for it to close
            cut = None
            for m in _END_RE.finditer(buf):
                end = m.end(1)
                if not final and m.group(2) == "" and end == len(buf):
                    break  # "3." or "..." may still continue with the next token
                head = buf[:end]
                if head.count("```") % 2 == 1 or _ABBREV_RE.search(head):
                    continue
                if len(speakable(head)) < MIN_SENTENCE_CHARS and not final:
                    continue
                cut = m.end()
                break
            if cut is None and len(buf) > MAX_SENTENCE_CHARS and buf.count("```") % 2 == 0:
                soft = max(buf.rfind(", ", 0, MAX_SENTENCE_CHARS), buf.rfind("; ", 0, MAX_SENTENCE_CHARS),
                           buf.rfind(": ", 0, MAX_SENTENCE_CHARS))
                cut = (soft + 2) if soft > 40 else (buf.rfind(" ", 0, MAX_SENTENCE_CHARS) + 1 or None)
            if cut is None:
                nl = buf.find("\n")
                if nl >= 0 and buf[:nl].count("```") % 2 == 0 and len(speakable(buf[:nl])) >= MIN_SENTENCE_CHARS:
                    cut = nl + 1  # a line break ends a sentence too
            if cut is None:
                break
            piece, self._buf = buf[:cut], buf[cut:]
            said = speakable(piece)
            if said:
                out.append(said)
                self.raw.append(piece)
        if final:
            said = speakable(self._buf)
            if said:
                out.append(said)
                self.raw.append(self._buf)
            self._buf = ""
        return out

    def feed(self, token: str) -> list[str]:
        self._buf += token
        return self._take(final=False)

    def flush(self) -> list[str]:
        return self._take(final=True)


# The model thinking aloud instead of answering. Qwen4 does it now and then even with reasoning off, in English
# whatever the conversation's language ("The user wrote ... which appears to be Icelandic. But the rules say ..."):
# read aloud, it went on for a minute and a half.
_REASONING_START_RE = re.compile(
    r"^\W*(?:(?:okay|ok|alright|so|wait|hmm+|well)\b[\s,.:!-]*)*"
    r"(?:the user\b|user (?:says|said|wrote|asks|asked|is)\b|according to (?:the )?(?:rules|instructions|system)\b|"
    r"the (?:rules|instructions|system prompt)\b|my (?:answer|response|reply) should\b|let me re-?read\b)",
    re.I,
)
_ENGLISH_WORDS = frozenset(
    "the user which should would appears wrote asked asking seems means message response respond answer reply "
    "they their this that what is are was i i'm i'll let we to of and it's previous current says said rules "
    "instructions looking actually".split()
)
#: words about the conversation itself rather than to the person in it
_META_WORDS = frozenset(
    "user user's assistant respond responded responding response instructions rules request prompt exchange "
    "history".split()
)


def looks_like_reasoning(sentence: str, lang: str) -> bool:
    """A sentence that is the model's own reasoning, not words for the person: it starts by talking about "the
    user" or the rules, or it is English talking about the user, the assistant, the rules (an English answer to an
    Italian conversation can be wanted: "parlami in inglese")."""
    text = sentence.strip()
    if not text:
        return False
    if _REASONING_START_RE.search(text):
        return True
    words = re.findall(r"[a-z']+", text.lower())
    english = sum(1 for w in words if w in _ENGLISH_WORDS)
    meta = len({w for w in words if w in _META_WORDS})
    return english >= 4 and english >= 0.3 * len(words) and meta >= 2
