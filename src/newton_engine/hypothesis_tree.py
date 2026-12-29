"""Persistent discovery ledger. Entries are never deleted: failures are kept as knowledge."""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

VALID_STATUSES = ("proposed", "verified", "survived_testing", "falsified")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class HypothesisLedger:
    """Append-only record of hypotheses and their evidence, stored as JSON."""

    def __init__(self, path: Optional[str | Path] = None) -> None:
        self.path = Path(path or os.environ.get("NEWTON_LEDGER") or Path.home() / ".newton" / "ledger.json")
        self._lock = threading.Lock()
        self._items: list[dict[str, Any]] = self._load()

    def _load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"ledger file is corrupt: {self.path}") from exc
        return list(data.get("hypotheses", []))

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"hypotheses": self._items}, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def _find(self, hypothesis_id: str) -> Optional[dict[str, Any]]:
        return next((h for h in self._items if h["id"] == hypothesis_id), None)

    def log_hypothesis(
        self,
        title: str,
        claim: str,
        assumptions_questioned: list[str],
        risky_predictions: list[str],
        parent_id: Optional[str] = None,
    ) -> dict[str, Any]:
        if not title or not claim:
            return {"status": "error", "message": "title and claim are required"}
        with self._lock:
            if parent_id and self._find(parent_id) is None:
                return {"status": "error", "message": f"unknown parent_id {parent_id}"}
            hid = uuid.uuid4().hex[:8]
            entry = {
                "id": hid,
                "title": title,
                "claim": claim,
                "assumptions_questioned": list(assumptions_questioned or []),
                "risky_predictions": list(risky_predictions or []),
                "parent_id": parent_id,
                "status": "proposed",
                "created_at": _now(),
                "history": [],
            }
            self._items.append(entry)
            self._save()
        return {"status": "logged", "id": hid, "hypothesis": entry}

    def update_hypothesis(self, hypothesis_id: str, status: str, evidence_note: str) -> dict[str, Any]:
        if status not in VALID_STATUSES:
            return {"status": "error", "message": f"status must be one of {VALID_STATUSES}"}
        with self._lock:
            entry = self._find(hypothesis_id)
            if entry is None:
                return {"status": "error", "message": f"unknown hypothesis id {hypothesis_id}"}
            entry["history"].append({"at": _now(), "from": entry["status"], "to": status,
                                     "evidence_note": evidence_note})
            entry["status"] = status
            self._save()
        return {"status": "updated", "id": hypothesis_id, "hypothesis": entry}

    def get_ledger(self) -> dict[str, Any]:
        with self._lock:
            items = [dict(h) for h in self._items]
        counts = {s: sum(1 for h in items if h["status"] == s) for s in VALID_STATUSES}
        return {"status": "ok", "count": len(items), "counts": counts, "hypotheses": items}

    # ---------- tree views ----------

    _SURVIVING = ("verified", "survived_testing")

    def get_tree(self) -> dict[str, Any]:
        """Nest hypotheses under their parent_id. Competing hypotheses are siblings."""
        with self._lock:
            items = [dict(h) for h in self._items]
        nodes = {h["id"]: {**h, "children": []} for h in items}
        roots: list[dict[str, Any]] = []
        for h in items:
            parent = h.get("parent_id")
            if parent and parent in nodes:
                nodes[parent]["children"].append(nodes[h["id"]])
            else:
                roots.append(nodes[h["id"]])
        return {"status": "ok", "roots": roots}

    def competing(self, hypothesis_id: str) -> dict[str, Any]:
        """Hypotheses that share a parent with this one (its rivals), excluding itself."""
        with self._lock:
            entry = self._find(hypothesis_id)
            if entry is None:
                return {"status": "error", "message": f"unknown hypothesis id {hypothesis_id}"}
            parent = entry.get("parent_id")
            rivals = [dict(h) for h in self._items
                      if h.get("parent_id") == parent and h["id"] != hypothesis_id]
        return {"status": "ok", "id": hypothesis_id, "rivals": rivals}

    def surviving_paths(self) -> dict[str, Any]:
        """Root-to-hypothesis chains for every hypothesis that is verified or survived testing.

        A falsified ancestor is shown in the chain, so the path reads as the full line of reasoning.
        """
        with self._lock:
            items = {h["id"]: dict(h) for h in self._items}
        paths = []
        for hid, h in items.items():
            if h["status"] not in self._SURVIVING:
                continue
            chain = []
            cur: Optional[dict[str, Any]] = h
            seen: set[str] = set()
            while cur is not None and cur["id"] not in seen:
                seen.add(cur["id"])
                chain.append({"id": cur["id"], "title": cur["title"], "status": cur["status"]})
                parent = cur.get("parent_id")
                cur = items.get(parent) if parent else None
            paths.append(list(reversed(chain)))
        return {"status": "ok", "count": len(paths), "paths": paths}


_default: Optional[HypothesisLedger] = None


def get_default_ledger() -> HypothesisLedger:
    global _default
    if _default is None:
        _default = HypothesisLedger()
    return _default
