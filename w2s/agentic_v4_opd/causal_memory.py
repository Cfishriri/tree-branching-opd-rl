"""Deterministic summaries derived exclusively from the student's visible context."""
import json
import re
from collections import defaultdict

from .protocol import digest

ACTOR_SYSTEM = "Choose a legal household action. Return Thought: (at most 48 tokens), then Action: command."
PUBLIC_KEYS = {"t", "goal", "obs", "admissible", "history_messages"}
ACTION_RE = re.compile(r"(?:^|\n)[ \t]*Action[ \t]*:[ \t]*([^\n]+)", re.I)


def public_copy(public):
    if set(public) - PUBLIC_KEYS or not PUBLIC_KEYS - {"t"} <= set(public):
        raise ValueError("Only the causal public context is accepted")
    history = []
    for item in public["history_messages"]:
        role, content = (item["role"], item["content"]) if isinstance(item, dict) else item
        if role not in ("assistant", "user") or not isinstance(content, str):
            raise ValueError("Public history role/content mismatch")
        history.append(dict(role=role, content=content))
    if len(history) % 2 or any(m["role"] != ("assistant" if i % 2 == 0 else "user") for i, m in enumerate(history)):
        raise ValueError("History must consist of complete assistant/user pairs")
    return dict(t=public.get("t", len(history) // 2), goal=str(public["goal"]), obs=str(public["obs"]),
        admissible=list(public["admissible"]), history_messages=history)


def student_messages(public):
    value = public_copy(public)
    return [dict(role="system", content=ACTOR_SYSTEM),
        dict(role="user", content=json.dumps(value, ensure_ascii=False, sort_keys=True))]


def template_ids(tokenizer, messages):
    return list(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False))


def truncate_student_public(public, tokenizer, max_prompt_tokens=7840):
    value = public_copy(public)
    while len(template_ids(tokenizer, student_messages(value))) > max_prompt_tokens:
        if not value["history_messages"]:
            raise ValueError("Goal/current observation/admissible alone exceed student prompt cap")
        del value["history_messages"][:2]
    return value


def _clip_text(text, tokenizer, maximum):
    # Decode/re-encode can change token boundaries: verify actual returned length.
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= maximum:
        return text
    for size in range(maximum, -1, -1):
        candidate = tokenizer.decode(ids[:size], skip_special_tokens=True)
        if len(tokenizer.encode(candidate, add_special_tokens=False)) <= maximum:
            return candidate
    return ""


def build_causal_summary(public_c_d, tokenizer, max_tokens=256):
    public = public_copy(public_c_d)
    if len(template_ids(tokenizer, student_messages(public))) > 7840:
        raise ValueError("Summary requires the already truncated student context")
    if not 0 <= max_tokens <= 256:
        raise ValueError("Summary token cap")
    history = public["history_messages"]
    first = public["t"] - len(history) // 2 + 1
    observations = [(first + i // 2, m["content"], history[i-1]["content"])
        for i, m in enumerate(history) if m["role"] == "user"]
    if not observations or observations[-1][:2] != (public["t"], public["obs"]):
        observations.append((public["t"], public["obs"], None))
    visits, sightings, invalid, repeats = {}, {}, [], defaultdict(list)
    previous_obs = None
    for step, obs, assistant in observations:
        # Assistant text is never scanned for facts; only its explicit Action can
        # be associated with a subsequent public invalid-feedback observation.
        for match in re.finditer(r"you (?:arrive|are) at\s+([a-z][a-z0-9_ ]*?\s+\d+)\b", obs, re.I):
            visits[match[1].strip().lower()] = step
        for match in re.finditer(r"\b([a-z][a-z0-9_]*\s+\d+)\b", obs, re.I):
            sightings[match[1].lower()] = (step, obs)
        if assistant and previous_obs is not None and re.search(r"nothing happens|invalid|cannot|can't|not a valid", obs, re.I):
            action = ACTION_RE.search(assistant)
            if action:
                invalid.append([step, action[1].strip(), digest(previous_obs)[:16]])
        repeats[obs].append(step)
        previous_obs = obs
    # Compact and deterministic; the observation text remains source evidence,
    # never a claim that historical object locations are still current.
    block = dict(visited_locations=[[name, visits[name]] for name in sorted(visits)],
        last_object_sightings=[[name, *sightings[name]] for name in sorted(sightings)],
        invalid_actions=sorted(invalid),
        repeated_obs=[[obs, steps[-2:]] for obs, steps in sorted(repeats.items()) if len(steps) > 1])
    text = json.dumps(block, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return _clip_text(text, tokenizer, max_tokens)


def teacher_messages(c_d, summary, tokenizer, *, max_input_tokens=8096):
    messages = student_messages(c_d)
    if len(tokenizer.encode(summary, add_special_tokens=False)) > 256:
        raise ValueError("Oversized summary")
    # Attach within the existing system message so the student's JSON remains
    # byte-for-byte unchanged. Shrink only the summary if template overhead grows.
    cap = len(tokenizer.encode(summary, add_special_tokens=False))
    while True:
        text = _clip_text(summary, tokenizer, cap)
        messages[0]["content"] = ACTOR_SYSTEM + "\nPublic observation memory (historical sightings, not current truth):\n" + text
        if len(template_ids(tokenizer, messages)) <= max_input_tokens:
            return messages
        cap -= 1
        if cap < 0:
            raise ValueError("Teacher template exceeds input cap")
