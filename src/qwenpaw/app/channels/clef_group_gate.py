# -*- coding: utf-8 -*-
"""System One (Cloudflare Clef / Gemini Decision) group-message reply & reaction gate."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.request

logger = logging.getLogger(__name__)

DEFAULT_CLEF_URL = "http://127.0.0.1:8787/v1/systemone"
DEFAULT_CLEF_MODEL = "clef-flash"
DEFAULT_CLEF_THRESHOLD = 0.65
DEFAULT_CLEF_REACT_THRESHOLD = 0.58
DEFAULT_GEMINI_REACT_THRESHOLD = 0.58
DEFAULT_CLEF_TIMEOUT_S = 3.5

REACTION_EMOJI_CRITERIA: Dict[str, str] = {
    "👍": "Agreement, confirmation, or task working ('駁左了', '收到', 'Can').",
    "🫡": "Salute, arrival/departure report ('歸家了', '出發'), or taking on duty.",
    "😂": "Funny joke, comedy, or laughing ('笑死', '哈哈', 'lol').",
    "🤣": "Hysterical laughter, extreme absurdity, or merciless roast.",
    "❤️": "Warm thanks, appreciation ('多謝', '唔該'), or wholesome affection.",
    "🔥": "Impressive tech feat, fast benchmark, merged PR, or hype.",
    "🎉": "Celebration, milestone reached, or congratulations.",
    "👀": "Mentioning the bot/AI in third person, gossip, or 'I see you'.",
    "🦀": "Signature BotA1 crab mark: teasing the tsundere bot or crab reference.",
    "🤔": "Weighing options, puzzling trade-off, or debugging mystery.",
    "🫠": "Work pain, blocked setup, sudden bans/outages, or melting from stress.",
    "💀": "Dead from exhaustion, doomed deadline, feeling old, or 'RIP'.",
    "😭": "Tragic bad luck, lost time/money, or emotional damage.",
    "😤": "Tsundere huff or righteous frustration at annoying rules.",
    "🙄": "Sassy eye-roll at a lame excuse, picky complaint, or bait.",
    "🤡": "Clowned by a vendor/system or absurd clown-world situation.",
    "🍿": "Grabbing popcorn to watch drama or a chaotic argument.",
    "💸": "Price hike ('貴咗'), expensive item, or wallet pain.",
    "🙏": "Polite gratitude, earnest thanks, or hoping something works.",
    "💪": "Cheering someone on or grinding through tough work.",
    "😮": "Genuine surprise or unexpected twist.",
    "🤯": "Mind-blown by a crazy trick or revelation.",
    "🤦": "Facepalm at a silly self-inflicted mistake or blunder.",
    "🤷": "Indecision, lazy/casual shrug ('我no idea', '冇所謂', '因為我懶').",
    "😏": "Smug grin, cheeky innuendo, or knowing tease.",
    "🙈": "Shy 'cannot unsee' or spicy/18+ topic.",
    "🥺": "Pitiful pleading or begging for mercy.",
    "😴": "Sleepy, late-night exhaustion, going to bed ('晚安').",
    "🎬": "Cinema, movie plans, IMAX/Dolby/TOHO showtimes ('睇戲').",
    "🎮": "Gaming session ('打cod', PC/console) or game talk.",
    "🍜": "Food, ramen, dinner, or hungry chat.",
    "☕": "Coffee break or morning vibe.",
    "🐛": "Software bug, broken code, or regression.",
    "🚀": "Deploying to production, shipping, or big speedup.",
    "💯": "Spot-on truth or 100% agreement.",
    "❄️": "Skiing, snow trip, or cold weather.",
}

OWNER_IDENTIFIERS = {"+85200000001", "85200000001", "10000000000001@lid"}

# Known peer bots sharing the same WhatsApp/Signal group so we never trigger
# bot-to-bot reply loops or mistake commands meant for another bot as ours.
DEFAULT_PEER_BOT_IDENTIFIERS = {
    "819000000001",  # Peer1 / Peer1
    "818000000002",  # Peer2 bot
}

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_SHORT_ACK_RE = re.compile(
    r"^(?:ok|okay|k|kk|yes|no|this|係|係喎|好|哦|噢|嗯|所以|唔知|[\W_]){1,4}$",
    re.IGNORECASE,
)
_DECLARATIVE_NON_Q_RE = re.compile(
    r"唔知(?:邊度|邊個|點解|點樣|幾時|幾多|咩)|(?:冇|無|好似冇)咩",
    re.IGNORECASE,
)
_QUESTION_RE = re.compile(
    r"[?？]|係唔係|係咪|好唔好|得唔得|有冇|有無|點解|點樣|點算|點睇|點諗|邊隻|幾多|幾時|邊個|邊度|嗎\s*$|呢\s*$",
    re.IGNORECASE,
)
_BOT_CALL_RE = re.compile(
    r"BotA|bota1|helper|BotP1|BotP|BotPersona|BotP2|botperson|BotP3",
    re.IGNORECASE,
)
_OTHER_BOT_NAME_RE = re.compile(
    r"\bhimi\b|Peer1|peer2|host001",
    re.IGNORECASE,
)
_BOT_BANNER_RE = re.compile(
    r"^(?:Cronjob Response:|♻️ Recovered reply|⚠️ Model fallback:)",
)

_CACHED_API_KEY: Optional[str] = None
_CACHED_API_KEY_MTIME: float = -1.0
_CACHED_API_KEY_PATH: str = ""
_ROLLING_GROUP_TURNS: Dict[str, List[Dict[str, Any]]] = {}
_LAST_BOT_REPLY_META: Dict[str, Dict[str, Any]] = {}
_MAX_ROLLING_TURNS = 8


@dataclass(frozen=True)
class ClefGateDecision:
    """Outcome of a System One group-reply and auto-reaction check."""

    should_reply: bool
    score: float
    threshold: float
    model: str
    reason: str
    elapsed_ms: float = 0.0
    reaction: Optional[str] = None
    react_score: float = 0.0


def _compact_turn_text(text: str, role: str = "user") -> str:
    """Compact a turn's text so long bot replies never bloat classifier context."""
    s = re.sub(r"⟦[^⟧]*⟧\s*$", "", text or "").strip()
    s = re.sub(r"\s+", " ", s)
    max_len = 260 if role == "assistant" else 300
    if len(s) <= max_len:
        return s
    return f"{s[:140]} … {s[-100:]}"


def _norm_sender_key(sender: str) -> str:
    """Extract canonical phone/id for comparing whether two turns are the same speaker."""
    s = str(sender or "").strip()
    m = re.search(r"\+?\d{8,15}", s)
    if m:
        return m.group(0).lstrip("+")
    return s.lower()


def _peer_bot_set() -> set[str]:
    extra = os.environ.get("QWENPAW_CLEF_PEER_BOTS", "").strip()
    if not extra:
        return DEFAULT_PEER_BOT_IDENTIFIERS
    merged = set(DEFAULT_PEER_BOT_IDENTIFIERS)
    for item in extra.split(","):
        norm = _norm_sender_key(item)
        if norm:
            merged.add(norm)
    return merged


def _is_peer_bot(sender: str, body: str = "") -> bool:
    if body and _BOT_BANNER_RE.match(body.lstrip()):
        return True
    norm = _norm_sender_key(sender)
    if not norm:
        return False
    peers = _peer_bot_set()
    return norm in peers or any(p in str(sender or "") for p in peers)


def _is_owner_sender(sender: str) -> bool:
    s = str(sender or "")
    norm = _norm_sender_key(s)
    return (
        norm in OWNER_IDENTIFIERS
        or f"+{norm}" in OWNER_IDENTIFIERS
        or any(tok in s for tok in OWNER_IDENTIFIERS)
    )


def _format_speaker_label(sender: str, role: str = "user", body: str = "") -> str:
    if role == "assistant":
        return "BotA (BotA1, assistant)"
    if role == "other_bot" or _is_peer_bot(sender, body):
        s = str(sender or "").strip()[:40] or "bot"
        return f"{s} [other_bot]" if "[other_bot]" not in s else s
    s = str(sender or "").strip()[:50]
    if _is_owner_sender(s) and "owner" not in s.lower():
        return f"{s} [owner]"
    return s or "member"


def _is_genuine_question(text: str) -> bool:
    """Detect whether text asks a real question after stripping URLs and declarative idioms."""
    without_urls = _URL_RE.sub(" ", text or "").strip()
    if not without_urls:
        return False
    scrubbed = _DECLARATIVE_NON_Q_RE.sub(" ", without_urls)
    return bool(_QUESTION_RE.search(scrubbed))


def _is_bare_url(text: str) -> bool:
    """True when the message is solely one or more URLs with no accompanying words."""
    s = (text or "").strip()
    if not _URL_RE.search(s):
        return False
    rem = _URL_RE.sub("", s).strip()
    return len(rem) == 0


def record_clef_group_turn(
    channel: str,
    group_id: str,
    sender: str,
    body: str,
    *,
    role: str = "user",
    addressed_to: Optional[str] = None,
) -> None:
    """Append a group message (human, peer bot, or assistant) to the rolling context window."""
    raw_body = body or ""
    eff_role = "other_bot" if role == "user" and _is_peer_bot(sender, raw_body) else role
    text = _compact_turn_text(raw_body, role=eff_role)
    if not text or not group_id:
        return
    key = f"{channel}:{group_id}"
    now = time.time()
    buf = _ROLLING_GROUP_TURNS.setdefault(key, [])
    if (
        eff_role == "assistant"
        and buf
        and buf[-1].get("role") == "assistant"
        and now - float(buf[-1].get("ts", 0)) < 5.0
    ):
        combined = f"{buf[-1].get('body', '')} {text}"
        buf[-1]["body"] = _compact_turn_text(combined, role="assistant")
        buf[-1]["ts"] = now
    else:
        buf.append(
            {
                "sender": _format_speaker_label(sender, role=eff_role, body=raw_body),
                "sender_key": _norm_sender_key(sender),
                "role": eff_role,
                "body": text,
                "ts": now,
            }
        )
    if len(buf) > _MAX_ROLLING_TURNS:
        _ROLLING_GROUP_TURNS[key] = buf[-_MAX_ROLLING_TURNS:]

    if eff_role == "assistant":
        last_user_key = _norm_sender_key(addressed_to or "")
        if not last_user_key:
            for item in reversed(buf[:-1]):
                if item.get("role") == "user" and item.get("sender_key"):
                    last_user_key = item["sender_key"]
                    break
        _LAST_BOT_REPLY_META[key] = {
            "ts": now,
            "addressed_sender_key": last_user_key,
        }


def _resolve_agy_api_key() -> str:
    """Resolve the local mantlet / agy-rrp Bearer key from env or config files."""
    global _CACHED_API_KEY, _CACHED_API_KEY_MTIME, _CACHED_API_KEY_PATH

    for env_name in ("QWENPAW_CLEF_API_KEY", "MANTLET_API_KEY", "AGY_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val

    candidates = (
        Path.home() / ".config" / "mantlet" / "mantlet.env",
        Path.home() / "projects" / "agy-rrp" / ".env",
    )
    for env_path in candidates:
        try:
            st = env_path.stat()
            p_str = str(env_path)
            if (
                _CACHED_API_KEY is not None
                and _CACHED_API_KEY_PATH == p_str
                and st.st_mtime == _CACHED_API_KEY_MTIME
            ):
                return _CACHED_API_KEY
            for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                if k.strip() in ("MANTLET_API_KEY", "AGY_API_KEY"):
                    key = v.strip().strip('"').strip("'")
                    if key:
                        _CACHED_API_KEY = key
                        _CACHED_API_KEY_MTIME = st.st_mtime
                        _CACHED_API_KEY_PATH = p_str
                        return key
        except OSError:
            continue
    return ""


def _post_systemone_sync(
    url: str,
    api_key: str,
    payload: Dict[str, Any],
    timeout_s: float,
) -> Dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _default_react_threshold_for(model: str) -> float:
    env_val = os.environ.get("QWENPAW_CLEF_REACT_THRESHOLD", "").strip()
    if env_val:
        return float(env_val)
    if "gemini-decision" in (model or "").lower():
        return DEFAULT_GEMINI_REACT_THRESHOLD
    return DEFAULT_CLEF_REACT_THRESHOLD


async def evaluate_group_message_with_clef(
    *,
    channel: str,
    group_id: str,
    sender: str,
    body: str,
    recent_history: Optional[List[Dict[str, Any]]] = None,
    has_media: bool = False,
    reply_to_sender: Optional[str] = None,
    enabled: bool = True,
    model: Optional[str] = None,
    threshold: Optional[float] = None,
    endpoint_url: Optional[str] = None,
    timeout_s: float = DEFAULT_CLEF_TIMEOUT_S,
    allow_fallback: bool = True,
) -> ClefGateDecision:
    """Ask System One (Gemini Decision / Cloudflare Clef) whether to reply or react."""
    eff_model = (
        model
        or os.environ.get("QWENPAW_CLEF_MODEL", "").strip()
        or DEFAULT_CLEF_MODEL
    )
    eff_threshold = (
        float(threshold)
        if threshold is not None
        else float(
            os.environ.get("QWENPAW_CLEF_THRESHOLD", "") or DEFAULT_CLEF_THRESHOLD
        )
    )
    eff_url = (
        endpoint_url
        or os.environ.get("QWENPAW_CLEF_URL", "").strip()
        or DEFAULT_CLEF_URL
    )

    env_gate = os.environ.get("QWENPAW_CLEF_GROUP_GATE", "").strip().lower()
    if not enabled or env_gate in ("0", "false", "no", "off"):
        return ClefGateDecision(
            should_reply=False,
            score=0.0,
            threshold=eff_threshold,
            model=eff_model,
            reason="disabled",
        )

    text = (body or "").strip()
    if not text:
        return ClefGateDecision(
            should_reply=False,
            score=0.0,
            threshold=eff_threshold,
            model=eff_model,
            reason="empty_body",
        )

    # Never reply to or react to another bot in the same group (prevents bot-to-bot loops).
    if _is_peer_bot(sender, text):
        return ClefGateDecision(
            should_reply=False,
            score=0.0,
            threshold=eff_threshold,
            model=eff_model,
            reason="peer_bot",
        )

    if _SHORT_ACK_RE.match(text):
        return ClefGateDecision(
            should_reply=False,
            score=0.0,
            threshold=eff_threshold,
            model=eff_model,
            reason="short_ack",
        )

    if _is_bare_url(text) and not has_media:
        return ClefGateDecision(
            should_reply=False,
            score=0.0,
            threshold=eff_threshold,
            model=eff_model,
            reason="bare_url",
        )

    now = time.time()
    key = f"{channel}:{group_id}"
    rolling = list(_ROLLING_GROUP_TURNS.get(key, []))
    source_history: List[Dict[str, Any]] = []

    def _normalize_hist_entry(h: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        raw_s = str(h.get("sender") or "")
        raw_b = str(h.get("body") or "")
        raw_r = str(h.get("role") or "user")
        eff_r = (
            "other_bot"
            if raw_r == "user" and _is_peer_bot(raw_s, raw_b)
            else raw_r
        )
        hb = _compact_turn_text(raw_b, role=eff_r)
        if not hb:
            return None
        return {
            "sender": _format_speaker_label(raw_s, role=eff_r, body=raw_b),
            "sender_key": _norm_sender_key(raw_s),
            "role": eff_r,
            "body": hb,
            "ts": float(h.get("ts") or now),
        }

    if rolling:
        seen_bodies = {h.get("body", "") for h in rolling}
        source_history.extend(rolling)
        for h in recent_history or []:
            nh = _normalize_hist_entry(h)
            if nh and nh["body"] not in seen_bodies:
                source_history.append(nh)
    else:
        for h in recent_history or []:
            nh = _normalize_hist_entry(h)
            if nh:
                source_history.append(nh)

    history_items = []
    for h in source_history[-6:]:
        item: Dict[str, Any] = {
            "sender": h.get("sender", "member"),
            "role": h.get("role", "user"),
            "text": h.get("body", ""),
        }
        ts_val = h.get("ts")
        if isinstance(ts_val, (int, float)) and ts_val > 1_000_000_000 and now >= ts_val:
            item["ts_ago_s"] = int(round(now - ts_val))
        history_items.append(item)

    cur_sender_key = _norm_sender_key(sender)
    bot_meta = _LAST_BOT_REPLY_META.get(key)
    last_bot_ts: Optional[float] = bot_meta["ts"] if bot_meta else None
    last_bot_target: Optional[str] = (
        bot_meta.get("addressed_sender_key") if bot_meta else None
    )
    if last_bot_ts is None:
        for idx in range(len(source_history) - 1, -1, -1):
            if source_history[idx].get("role") == "assistant":
                t_val = source_history[idx].get("ts")
                last_bot_ts = float(t_val) if isinstance(t_val, (int, float)) else now - 30.0
                for j in range(idx - 1, -1, -1):
                    if source_history[j].get("role") == "user":
                        last_bot_target = source_history[j].get("sender_key")
                        break
                break

    secs_since_bot = (
        int(max(0.0, now - last_bot_ts)) if last_bot_ts is not None else None
    )
    same_speaker_as_bot_turn = bool(
        cur_sender_key and last_bot_target and cur_sender_key == last_bot_target
    )
    other_humans_spoke = False
    if last_bot_ts is not None:
        for h in reversed(source_history):
            if h.get("role") == "assistant":
                break
            sk = h.get("sender_key")
            if h.get("role") == "user" and sk and cur_sender_key and sk != cur_sender_key:
                other_humans_spoke = True
                break

    last_turn_was_other_bot = bool(
        source_history and source_history[-1].get("role") == "other_bot"
    )
    mentions_other_bot = bool(_OTHER_BOT_NAME_RE.search(text))
    calls_bot_by_name = bool(_BOT_CALL_RE.search(text))
    is_question = _is_genuine_question(text)

    session_signals: Dict[str, Any] = {
        "seconds_since_bot_last_replied": secs_since_bot,
        "last_bot_reply_was_to_current_sender": same_speaker_as_bot_turn,
        "other_humans_spoke_since_bot_reply": other_humans_spoke,
        "last_turn_was_other_bot": last_turn_was_other_bot,
        "mentions_other_bot_or_host": mentions_other_bot,
        "current_sender_is_owner": _is_owner_sender(sender),
        "is_question": is_question,
        "calls_bot_by_name": calls_bot_by_name,
        "has_media": bool(has_media),
    }
    if reply_to_sender:
        session_signals["reply_to_sender"] = _format_speaker_label(reply_to_sender)

    payload: Dict[str, Any] = {
        "model": eff_model,
        "state": {
            "bot_name": "BotA (BotA1 / BotPersona)",
            "bot_aliases": [
                "BotA",
                "BotA1",
                "bota1",
                "Helper",
                "BotP1",
                "BotP",
                "BotPersona",
                "BotP2",
                "BotPerson",
                "BotP3",
            ],
            "other_bots_in_group": [
                "Peer1 / Peer1 (+819000000001, host: host001)",
                "Peer2 (+818000000002)",
            ],
            "channel": channel,
            "group_id": str(group_id)[:40],
            "session_signals": session_signals,
            "recent_messages": history_items,
            "current_message": {
                "sender": _format_speaker_label(sender, role="user", body=text),
                "role": "user",
                "text": _compact_turn_text(text, role="user"),
            },
        },
        "questions": {
            "should_reply": {
                "type": "noul",
                "instructions": (
                    "Decide whether the AI assistant (BotA / BotA1 / BotPersona) "
                    "should reply to current_message in a multi-human, multi-bot group chat."
                ),
                "criteria": {
                    "true": (
                        "current_message directly addresses or calls THIS assistant by any of "
                        "its own aliases ('BotA', 'BotA1', 'bota1', 'Helper', 'BotP1', 'BotP', "
                        "'BotPersona', 'BotP2', 'BotPerson'), EVEN IF the command is short or "
                        "imperative without a question mark (e.g. 'BotA 試試佢', 'BotA1搞搞佢', "
                        "'BotPersona 快幫'), OR continues an active turn with THIS assistant, "
                        "OR asks a concrete technical, factual, translation, or practical "
                        "question meant for the assistant rather than a specific human peer."
                    ),
                    "false": (
                        "current_message is replying to or instructing ANOTHER bot in the group "
                        "([other_bot], Peer1/Peer1, Peer2, or host001), OR is a human asking another "
                        "human peer about that peer's own PR/plugin/status using second-person '你' "
                        "during human-to-human chat, OR mentions the assistant only in third-person "
                        "commentary to another human, OR is casual human banter, status remarks, "
                        "or pasted snippets where an unprompted bot reply would be intrusive."
                    ),
                },
            },
            "should_react": {
                "type": "noul",
                "instructions": (
                    "If the assistant does NOT send a text reply, should it put a lightweight "
                    "emoji reaction on current_message like a human group member would?"
                ),
                "criteria": {
                    "true": (
                        "current_message shares a status update or achievement ('駁左了', "
                        "'merged', '搞掂', '歸家了'), vents about work/life/exhaustion ('連環境都未開到', "
                        "'老了老了', '貴咗', '好煩', '去瞓先'), tells a joke, blunder, or spicy remark "
                        "('笑死', '18+'), talks about hobbies ('睇戲', '打cod'), expresses thanks "
                        "('多謝', '唔該'), or mentions the bot/tech in third person ('BotA1 反應仲快過我') "
                        "where a single emoji reaction feels natural, expressive, and socially warm."
                    ),
                    "false": (
                        "current_message is routine mundane logistics between humans ('幾點食飯', "
                        "'我行去車站緊', '喺邊'), a dry pasted changelog/commit/log line without "
                        "commentary, a neutral conversational pointer ('我個問題係...', '無錯...'), "
                        "or directed at another bot — where reacting would be noisy."
                    ),
                },
            },
            "reaction_emoji": {
                "type": "choice",
                "instructions": (
                    "Pick the single most expressive, context-fitting emoji reaction for "
                    "current_message. Prefer specific situational emojis (e.g. 🫠/💀/💸/🎬/🎮/🙈/🙄/🫡/🤷/🤦/😴/🦀) "
                    "over generic 👍 when a specific one fits."
                ),
                "criteria": REACTION_EMOJI_CRITERIA,
            },
        },
    }

    t0 = time.monotonic()
    api_key = _resolve_agy_api_key()
    used_model = eff_model
    try:
        try:
            resp = await asyncio.to_thread(
                _post_systemone_sync,
                eff_url,
                api_key,
                payload,
                timeout_s,
            )
        except Exception as primary_exc:
            # Automatic fallback to clef-flash if gemini-decision hits rate limit or timeout
            if allow_fallback and "gemini-decision" in eff_model.lower():
                logger.warning(
                    "%s: clef_group_gate primary model=%s failed (%s), retrying with clef-flash",
                    channel,
                    eff_model,
                    str(primary_exc)[:120],
                )
                used_model = "clef-flash"
                fallback_payload = {**payload, "model": used_model}
                resp = await asyncio.to_thread(
                    _post_systemone_sync,
                    eff_url,
                    api_key,
                    fallback_payload,
                    timeout_s,
                )
            else:
                raise

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        answers = (resp.get("result") or resp).get("answers") or {}
        ans = answers.get("should_reply")
        if isinstance(ans, dict):
            raw_score = ans.get("noul", ans.get("probability", 0.0))
        elif isinstance(ans, (int, float)):
            raw_score = float(ans)
        else:
            raw_score = 0.0
        score = float(raw_score)
        should_reply = score >= eff_threshold

        ans_react = answers.get("should_react")
        if isinstance(ans_react, dict):
            react_score = float(ans_react.get("noul", ans_react.get("probability", 0.0)))
        elif isinstance(ans_react, (int, float)):
            react_score = float(ans_react)
        else:
            react_score = 0.0

        ans_emoji = answers.get("reaction_emoji")
        chosen_emoji: Optional[str] = None
        emoji_conf = 0.0
        if isinstance(ans_emoji, dict):
            c_val = ans_emoji.get("choice")
            probs = ans_emoji.get("probabilities") or {}
            if isinstance(c_val, str) and c_val.strip():
                chosen_emoji = c_val.strip()
                emoji_conf = max(
                    float(probs.get(chosen_emoji, 0.0) or 0.0),
                    float(ans_emoji.get("confidence", 0.0) or 0.0),
                )

        react_threshold = _default_react_threshold_for(used_model)
        reaction: Optional[str] = None
        if not should_reply and chosen_emoji:
            if react_score >= react_threshold or (
                "gemini-decision" not in used_model.lower()
                and react_score >= 0.52
                and emoji_conf >= 0.48
            ):
                reaction = chosen_emoji

        logger.info(
            "%s: clef_group_gate group=%s sender=%s model=%s score=%.4f threshold=%.2f reply=%s react=%s(%.2f/%.2f) (%.0fms) sigs=%s body=%r",
            channel,
            str(group_id)[:20],
            _format_speaker_label(sender)[:28],
            used_model,
            score,
            eff_threshold,
            should_reply,
            reaction or "-",
            react_score,
            emoji_conf,
            elapsed_ms,
            {
                "bot_ago": secs_since_bot,
                "same_spk": same_speaker_as_bot_turn,
                "other_bot": last_turn_was_other_bot,
                "q": is_question,
                "call": calls_bot_by_name,
            },
            text[:60],
        )
        return ClefGateDecision(
            should_reply=should_reply,
            score=score,
            threshold=eff_threshold,
            model=used_model,
            reason="clef",
            elapsed_ms=elapsed_ms,
            reaction=reaction,
            react_score=react_score,
        )
    except Exception as exc:
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        err_msg = str(exc)
        if api_key:
            err_msg = err_msg.replace(api_key, "[redacted]")
        logger.warning(
            "%s: clef_group_gate error after %.0fms (%s), falling back to no-reply",
            channel,
            elapsed_ms,
            err_msg[:160],
        )
        return ClefGateDecision(
            should_reply=False,
            score=0.0,
            threshold=eff_threshold,
            model=used_model,
            reason="error",
            elapsed_ms=elapsed_ms,
        )
