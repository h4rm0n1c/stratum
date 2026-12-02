"""Prepare and validate source-backed semantic review packs, never training data.

One pack row per episode keeps context once rather than duplicating a session for
each decision. Ranges are half-open positions into the episode's event catalog.
Validation checks identity, evidence references and annotation structure; it
does not certify a judge's conclusions or execute a proposed correction.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from .normalization import NORMALIZATION_VERSION, content_sha256, normalizer_fingerprint
from .episodes import build_episode, decision_windows, structural_evidence

REVIEW_VERSION = "magpie-episode-review-v1"
QUALITIES = {"excellent", "ordinary", "poor", "uncertain"}


def review_record(normalized: dict[str, Any]) -> dict[str, Any]:
    """Rebuild evidence from authoritative source, rejecting altered projections."""
    status = normalized["normalization"]
    if status.get("version") != NORMALIZATION_VERSION or status.get("fingerprint") != normalizer_fingerprint():
        raise ValueError("stale normalization; regenerate from source")
    provenance = normalized["provenance"]
    raw = normalized["source_record"]
    if content_sha256(raw) != provenance["source_sha256"]:
        raise ValueError("source hash mismatch")
    episode = build_episode(raw, source_kind=provenance["source_kind"], source_id=provenance["source_id"])
    windows, evidence = decision_windows(episode), structural_evidence(episode)
    if (episode != normalized["episode"] or windows != normalized["decision_windows"]
            or evidence != normalized["structural_evidence"]):
        raise ValueError("episode projection differs from source evidence")
    return {"version": REVIEW_VERSION, "normalized_record_sha256": content_sha256(normalized),
            "provenance": deepcopy(provenance), "episode": episode,
            "decision_windows": windows, "structural_evidence": evidence,
            "normalization_issues": deepcopy(status["issues"]),
            "translation_proposals": deepcopy(normalized["translation_proposals"]),
            "review_state": "pending", "training_ready": False,
            "limits": ["Only captured tool decisions are indexed; text-only decisions are not covered.",
                       "Storage order is not proof of complete causal or concurrent history.",
                       "Unknown context and environment require evaluator abstention where material.",
                       "Quality labels are judgments, not rewards or execution verification.",
                       "Post-action evidence belongs to the evaluator, never the actor input."]}


def validate_review(record: dict[str, Any], normalized: dict[str, Any]) -> list[str]:
    """Only annotations may change; all evidence must match captured source."""
    expected = review_record(normalized)
    if not isinstance(record, dict):
        return ["review record must be an object"]
    candidate = deepcopy(record)
    errors = []
    windows = candidate.get("decision_windows")
    if not isinstance(windows, list) or len(windows) != len(expected["decision_windows"]):
        return ["decision windows changed"]
    event_ids = {e["event_id"] for e in expected["episode"]["events"]}
    for i, window in enumerate(windows):
        if not isinstance(window, dict):
            return [f"decision {i}: expected object"]
        annotation = window.get("annotation")
        window["annotation"] = None
        if annotation is None:
            continue
        prefix = f"decision {i}: "
        if not isinstance(annotation, dict):
            errors.append(prefix + "annotation must be an object")
            continue
        if set(annotation) - {"quality", "rationale", "evidence_event_ids", "reviewer", "correction"}:
            errors.append(prefix + "unknown annotation fields")
        quality = annotation.get("quality")
        if not isinstance(quality, str) or quality not in QUALITIES:
            errors.append(prefix + "invalid quality")
        if not isinstance(annotation.get("rationale"), str) or not annotation["rationale"].strip():
            errors.append(prefix + "rationale required, including reasons for uncertainty")
        references = annotation.get("evidence_event_ids")
        if not isinstance(references, list) or any(not isinstance(r, str) or r not in event_ids for r in references):
            errors.append(prefix + "invalid evidence references")
        elif quality != "uncertain" and not references:
            errors.append(prefix + "quality judgments require captured evidence")
        reviewer = annotation.get("reviewer")
        if not isinstance(reviewer, dict) or any(not isinstance(reviewer.get(k), str) or not reviewer[k].strip()
                                                for k in ("id", "method", "version")):
            errors.append(prefix + "reviewer id, method and version required")
        correction = annotation.get("correction")
        if correction is not None:
            if (not isinstance(correction, dict) or set(correction) != {"status", "text"}
                    or correction.get("status") != "proposed" or not isinstance(correction.get("text"), str)
                    or not correction["text"].strip()):
                errors.append(prefix + "correction must be proposed text; verification is not implemented")
    if candidate != expected:
        errors.append("immutable review evidence or boundary changed")
    return errors


def prepare_file(source: Path, output: Path, *, limit: int | None = None) -> dict[str, int]:
    """Prepare or extend an unchanged source prefix without discarding judgments.

    Existing evidence must still validate against the current source and code.
    Changed/reordered snapshots require a new output path; migration is explicit.
    A shorter limit may never truncate an existing review. Publication is atomic.
    """
    if source.resolve() == output.resolve():
        raise ValueError("review output must differ from normalized source")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {"episodes": 0, "decisions": 0, "episodes_with_issues": 0, "annotations": 0}
    temporary = None
    try:
        existing_context = output.open(encoding="utf-8") if output.exists() else nullcontext(None)
        with existing_context as existing, source.open() as incoming, tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                dir=output.parent, prefix=output.name + ".", suffix=".tmp", delete=False) as outgoing:
            temporary = Path(outgoing.name)
            previous = (json.loads(line) for line in existing if line.strip()) if existing is not None else iter(())
            for line in incoming:
                if not line.strip():
                    continue
                if limit is not None and counts["episodes"] >= limit:
                    break
                normalized = json.loads(line)
                record = review_record(normalized)
                saved = next(previous, None)
                if saved is not None:
                    problems = validate_review(saved, normalized)
                    if problems:
                        raise ValueError("existing review differs from current source or contract; "
                                         "use a new output path for this snapshot: " + "; ".join(problems))
                    record = saved
                outgoing.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                counts["episodes"] += 1
                counts["decisions"] += len(record["decision_windows"])
                counts["annotations"] += sum(w["annotation"] is not None for w in record["decision_windows"])
                counts["episodes_with_issues"] += bool(record["episode"]["issues"] or record["normalization_issues"])
            if next(previous, None) is not None:
                raise ValueError("preparation would truncate existing review; use a new output path")
            outgoing.flush()
            os.fsync(outgoing.fileno())
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return counts


def validate_file(source: Path, review: Path) -> dict[str, Any]:
    counts: dict[str, Any] = {"episodes": 0, "annotations": 0, "errors": []}
    with source.open() as incoming, review.open() as outgoing:
        originals = (json.loads(line) for line in incoming if line.strip())
        for number, line in enumerate(outgoing, 1):
            if not line.strip():
                continue
            original = next(originals, None)
            if original is None:
                counts["errors"].append({"line": number, "errors": ["review exceeds source length"]})
                break
            record = json.loads(line)
            problems = validate_review(record, original)
            counts["episodes"] += 1
            if problems:
                counts["errors"].append({"line": number, "errors": problems})
            else:
                counts["annotations"] += sum(w["annotation"] is not None for w in record["decision_windows"])
        if counts["episodes"] == 0 and next(originals, None) is not None:
            counts["errors"].append({"line": 0, "errors": ["empty review for nonempty source"]})
    # A bounded prefix review is valid. This is never a claim of corpus coverage.
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prepare", "validate"])
    parser.add_argument("normalized", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.step == "validate" and args.limit is not None:
        parser.error("--limit applies to preparation only")
    try:
        result = (prepare_file(args.normalized, args.review, limit=args.limit) if args.step == "prepare"
                  else validate_file(args.normalized, args.review))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Review failed: {exc}\n")
    print(json.dumps(result))
    if result.get("errors"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
