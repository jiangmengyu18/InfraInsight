"""Local review queue. Derive bounded evidence from counters, never from instructions."""
from collections import Counter
import json
import re

import quality
from core import ROOT, save


def read(path, default):
    return json.loads(path.read_text("utf8")) if path.exists() else default


def signal(queue, key, **evidence):
    queue[key] = {"status": "open", "evidence": evidence}


def routes(queue, changed, state):
    # Ignore the initial inventory and unchanged historical collisions.
    if not isinstance(changed, list) or not changed:
        return
    catalog = read(state / "capabilities.json", {})
    paths = set(changed)
    affected = {k for k, v in catalog.get("by_name", {}).items() if paths.intersection(v)}
    overlap = sum(k in affected for k in catalog.get("same_name", {}))
    aliases = sum(bool(affected.intersection(group)) for group in catalog.get("same_description", []))
    signal(queue, "routing", changed=len(paths), shared_names=overlap, shared_descriptions=aliases)


def feature_changes(state, root=ROOT):
    """Track public capability identifiers and hashes only, including subfeatures."""
    if len(root.parents) < 3:
        return []
    manifest = root.parents[2] / "infra.json"
    if not manifest.is_file():
        return []
    current = {}
    for name, item in read(manifest, {})["skills"].items():
        if not re.fullmatch("[a-z0-9-]+", name):
            raise ValueError("invalid skill name")
        path = root.parent / name / "SKILL.md"
        text = path.read_text("utf8")
        current[name] = quality.digest([item, text])
    target = state / "managed-features.json"
    old = read(target, None)
    if old != current:
        save(target, current)
    return [] if old is None else sorted(k for k in old.keys() | current.keys() if old.get(k) != current.get(k))


def discover(record, tags, changed, state):
    history = read(state / "trends.json", [])
    previous = history[-1].get("optimization", {}) if history else {}
    now = record["started"]
    # Unreviewed work survives interruptions. Observations wait for fresh evidence.
    queue = {k: v for k, v in previous.items() if v["status"] in ("open", "observe")
             and 0 <= now - v["since"] < 30 * 86400}
    metrics = record["metrics"]
    events = record["events"]
    feedback = {k: tags[k] for k in ("correction", "failure", "confusion", "efficiency") if tags.get(k)}
    if feedback:
        signal(queue, "feedback", **feedback)
    errors = events.get("possible_errors", 0)
    if errors or metrics.get("possible_retries"):
        signal(queue, "errors", possible_errors=errors, retries=metrics.get("possible_retries", 0))
    comparable = quality.compare(history[-7:] + [record])
    for key, count in metrics.items():
        if not key.startswith("repeat.") or not count:
            continue
        tag = key[7:]
        if not re.fullmatch("[a-z_]{1,48}", tag):
            continue
        delta = comparable.get(tag, {}).get("repeat_delta_pp")
        recurring = any(r["metrics"].get(key, 0) for r in history[-7:])
        if (delta is not None and delta > 0) or (recurring and count >= 2):
            signal(queue, "repeat." + tag, calls=metrics.get("sample." + tag),
                   repeated=count, change_pp=delta)
    routes(queue, changed, state)
    updated = feature_changes(state)
    if updated:
        signal(queue, "features", skills=updated)
    audit = quality.skill_sizes(state)
    if audit["duplicate_lines"]:
        fingerprint = quality.digest(audit["duplicate_lines"])
        last = next((r["optimization"]["rules"] for r in reversed(history)
                     if "rules" in r.get("optimization", {})), {})
        if last.get("evidence", {}).get("fingerprint") != fingerprint:
            signal(queue, "rules", duplicate_lines=len(audit["duplicate_lines"]), fingerprint=fingerprint)
    else:
        queue.pop("rules", None)
    # Only complete intervals are comparable. Check again as more samples arrive.
    windows = quality.effects(history[-30:], quality.recent_fixes(state, now))
    for key in list(queue):
        if key.startswith("followup.") and key.split(".", 1)[1] not in windows:
            del queue[key]
    for sha, window in windows.items():
        key = "followup." + sha
        if window["insufficient"]:
            if window["after"]["rounds"] < 7:
                queue[key] = {"status": "observe", "evidence": {"insufficient": True}}
            else:
                queue.pop(key, None)
            continue
        evidence = {"delta": window["delta"], "review": window["review"]}
        last = next((r["optimization"][key] for r in reversed(history)
                     if key in r.get("optimization", {})), {})
        if last.get("evidence") != evidence:
            signal(queue, key, **evidence)
    for value in queue.values():
        value.setdefault("since", now)
    return queue


def refresh(state, changed):
    path = state / "running.json"
    record = read(path, {})
    queue = record.setdefault("optimization", {})
    routes(queue, changed, state)
    updated = feature_changes(state) if changed is not None else []
    if updated:
        signal(queue, "features", skills=updated)
    if changed or updated:
        for value in queue.values():
            value.setdefault("since", record["started"])
        save(path, record)
    return {"optimization": queue, "changed_entries": changed or []}


def flag(state, category):
    """Allow semantic review of untagged feedback without storing free text."""
    if category not in {"workflow", "routing", "rules", "performance", "features", "compatibility"}:
        raise ValueError("unsupported category")
    path = state / "running.json"
    record = read(path, {})
    if not record.get("started"):
        raise ValueError("no active plugin inspection")
    key = "review." + category
    queue = record.setdefault("optimization", {})
    if key not in queue:
        signal(queue, key, manual_review=True)
        queue[key]["since"] = record["started"]
        save(path, record)
    return {key: queue[key]}


def decide(state, keys, status, commit=None):
    path = state / "running.json"
    record = read(path, {})
    queue = record.get("optimization", {})
    if status not in {"fixed", "reverted", "reviewed", "observe", "recommend"}:
        raise ValueError("invalid decision")
    if not keys or any(k not in queue for k in keys):
        raise ValueError("unknown review item")
    if status in {"fixed", "reverted"}:
        if not commit or not re.fullmatch("[a-f0-9]{40}", commit):
            raise ValueError("require verified commit")
    elif commit:
        raise ValueError("unexpected commit")
    for key in keys:
        item = queue[key]
        if item["status"] not in {"open", "observe"} and (item["status"], item.get("commit")) != (status, commit):
            raise ValueError("review item already closed")
        item["status"] = status
        if commit:
            item["commit"] = commit
    save(path, record)
    return summary(record)


def summary(record):
    queue = record.get("optimization", {})
    return {"counts": dict(Counter(v["status"] for v in queue.values())),
            "pending": [k for k, v in queue.items() if v["status"] in ("open", "observe")]}
