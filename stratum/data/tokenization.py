"""Streaming, resumable tokenization of the versioned Magpie boundary.

This produces inspection/activation-calibration data, NOT supervised targets or
RL rewards. Hugging Face owns chat formatting and special-token semantics;
Gigatoken is an optional, parity-checked encoding engine only.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import time
from typing import Any

from .normalization import (
    NORMALIZATION_VERSION, canonical_json, content_sha256, normalize_record,
    normalizer_fingerprint,
)

TOKENIZATION_VERSION = "magpie-tokenization-v1"


class ProjectionError(ValueError):
    """A source projection cannot safely be rendered with this template."""


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _strict_json_object(value: str) -> dict:
    def unique(pairs):
        result = {}
        for key, item in pairs:
            if key in result:
                raise ProjectionError("duplicate_tool_argument_key")
            result[key] = item
        return result

    try:
        parsed = json.loads(value, object_pairs_hook=unique,
                            parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
    except ValueError as exc:
        raise ProjectionError("invalid_tool_arguments") from exc
    if not isinstance(parsed, dict):
        raise ProjectionError("non_object_tool_arguments")
    return parsed


def _qwen_xml_call_present(text: str, function: dict) -> bool:
    """Check Qwen3.5's native XML call syntax without rewriting that syntax."""
    for match in re.finditer(r"<tool_call>\n<function=([^<>\n]+)>\n(.*?)</function>\n</tool_call>", text, re.DOTALL):
        if match[1] != function["name"]:
            continue
        body, arguments, position = match[2], {}, 0
        for parameter in re.finditer(r"<parameter=([^<>\n]+)>\n(.*?)\n</parameter>\n", body, re.DOTALL):
            if parameter.start() != position or parameter[1] in arguments:
                break
            arguments[parameter[1]] = parameter[2]
            position = parameter.end()
        else:
            if position != len(body) or arguments.keys() != function["arguments"].keys():
                continue
            for name, expected in function["arguments"].items():
                actual = arguments[name]
                if isinstance(expected, (dict, list)):
                    try:
                        if json.loads(actual) != expected:
                            break
                    except ValueError:
                        break
                elif actual != str(expected):
                    break
            else:
                return True
    return False


def source_messages(row: dict) -> tuple[list[dict], list | None]:
    """Check the boundary against its source, then adapt argument syntax only.

    Do not use the legacy target tool schemas, rename roles/tools, translate
    actions, strip result formatting, or guess missing tool definitions.
    """
    norm = row.get("normalization", {})
    if norm.get("version") != NORMALIZATION_VERSION or norm.get("fingerprint") != normalizer_fingerprint():
        raise ProjectionError("stale_normalization")
    provenance = row.get("provenance", {})
    if content_sha256(row["source_record"]) != provenance.get("source_sha256"):
        raise ProjectionError("source_hash_mismatch")
    rebuilt = normalize_record(row["source_record"], source=row["source"],
                               source_kind=provenance["source_kind"],
                               source_id=provenance["source_id"], provenance=provenance)
    for key in ("row_id", "provenance", "messages", "episode", "decision_windows", "structural_evidence", "normalization"):
        if row.get(key) != rebuilt.get(key):
            raise ProjectionError("projection_mismatch")
    counts = norm["projection_counts"]
    if any(counts["source_" + kind] != counts["projected_" + kind] for kind in ("calls", "results")):
        raise ProjectionError("tool_projection_loss")
    # Timing/context gaps remain explicit lineage, but are not evidence that the
    # message projection is lossy. Other unresolved issues require inspection.
    if any(issue["kind"] != "episode_index_requires_review" for issue in norm.get("issues", [])):
        raise ProjectionError("unresolved_projection_issue")
    messages = deepcopy(row["messages"])
    if not messages:
        raise ProjectionError("empty_messages")
    for message in messages:
        if message.get("role") not in {"system", "developer", "user", "assistant", "tool"}:
            raise ProjectionError("unsupported_role")
        if not isinstance(message.get("content", ""), str):
            raise ProjectionError("non_text_content")
        for call in message.get("tool_calls") or []:
            call.pop("translation", None)
            function = call.get("function", {})
            if not isinstance(function.get("name"), str) or not function["name"]:
                raise ProjectionError("missing_tool_name")
            args = function.get("arguments")
            if isinstance(args, str):
                function["arguments"] = _strict_json_object(args)
            elif not isinstance(args, dict):
                raise ProjectionError("non_object_tool_arguments")
    tools = row["source_record"].get("tools")
    if tools is not None and not isinstance(tools, list):
        raise ProjectionError("non_list_source_tools")
    return messages, tools


class Encoder:
    def __init__(self, tokenizer: Any, *, backend: str = "hf", template_kwargs: dict | None = None):
        if backend not in {"hf", "gigatoken"}:
            raise ValueError("backend must be hf or gigatoken")
        if not getattr(tokenizer, "chat_template", None):
            raise ValueError("Tokenizer must supply its model chat template")
        if not getattr(tokenizer, "is_fast", False):
            raise ValueError("A fast Hugging Face tokenizer is required for reproducible vocabulary identity")
        self.tokenizer = tokenizer
        self.backend = backend
        self.template_kwargs = template_kwargs or {}
        if {"tokenize", "add_generation_prompt", "tools", "return_dict"} & self.template_kwargs.keys():
            raise ValueError("Reserved chat-template argument")
        self.identity = {
            "version": TOKENIZATION_VERSION,
            "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "tokenizer_class": type(tokenizer).__name__,
            "name_or_path": str(getattr(tokenizer, "name_or_path", "")),
            "tokenizer_json_sha256": hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
            "special_tokens_map": tokenizer.special_tokens_map,
            "chat_template": tokenizer.chat_template,
            "template_kwargs": self.template_kwargs,
            "transformers": package_version("transformers"),
            "tokenizers": package_version("tokenizers"),
            "backend": backend,
            "gigatoken": package_version("gigatoken") if backend == "gigatoken" else None,
        }
        self.fingerprint = content_sha256(self.identity)
        self.fast = None
        if backend == "gigatoken":
            try:
                from gigatoken import Tokenizer
            except ImportError as exc:
                raise RuntimeError("Install stratum[tokenization] to use Gigatoken") from exc
            self.fast = Tokenizer(tokenizer).as_hf()
            probes = ["", "hello\nworld", "你好 🦜 café e\u0301\t\r\n", "  a   b\n\n"]
            probes.extend(str(v) for v in tokenizer.all_special_tokens)
            if self.encode(probes) != self.reference(probes):
                raise RuntimeError("Gigatoken failed tokenizer parity probes")

    def reference(self, texts: list[str]) -> list[list[int]]:
        return self.tokenizer(texts, add_special_tokens=False, truncation=False,
                              padding=False)["input_ids"]

    def encode(self, texts: list[str]) -> list[list[int]]:
        engine = self.fast if self.fast is not None else self.tokenizer
        return engine(texts, add_special_tokens=False, truncation=False, padding=False)["input_ids"]

    def render(self, row: dict) -> tuple[str, dict]:
        messages, tools = source_messages(row)
        kwargs = dict(self.template_kwargs, tools=tools, add_generation_prompt=False)
        try:
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)
        except Exception as exc:
            raise ProjectionError("template_render_error") from exc
        if not isinstance(text, str) or not text:
            raise ProjectionError("empty_template_output")
        decoder = json.JSONDecoder()
        objects = []
        if any(message.get("tool_calls") for message in messages):
            for i, char in enumerate(text):
                if char == "{":
                    try:
                        obj, _ = decoder.raw_decode(text, idx=i)
                        objects.append(obj)
                    except ValueError:
                        pass
        # Templates sometimes silently drop earlier thoughts, developer messages,
        # tool calls, or observations. These are conservative omission checks,
        # not a proof of source replay; training_ready remains false.
        for message in messages:
            for key in ("content", "reasoning_content"):
                value = message.get(key)
                if isinstance(value, str) and value and value not in text:
                    raise ProjectionError("template_omits_" + key)
            for call in message.get("tool_calls") or []:
                function = call["function"]
                if function["name"] not in text:
                    raise ProjectionError("template_omits_tool_call")
                # Match an actual JSON argument object, not substrings (escaping,
                # Unicode and formatting vary between templates).
                expected = function["arguments"]
                found = any(obj == expected or (isinstance(obj, dict) and obj.get("name") == function["name"]
                                                and obj.get("arguments") == expected) for obj in objects)
                if not found and not _qwen_xml_call_present(text, function):
                    raise ProjectionError("template_omits_tool_arguments")
        return text, {"conversation": messages, **kwargs}

    def chat_ids(self, rendering: dict) -> list[int]:
        return self.tokenizer.apply_chat_template(tokenize=True, return_dict=False, **rendering)


def tokenize_file(source: Path, output: Path, encoder: Encoder, *, cache: Path,
                  max_length: int = 32768, batch_size: int = 16,
                  verify_every: int = 1, batch_chars: int = 2_000_000) -> dict:
    """Atomically rebuild outputs; durable content-addressed cache resumes work.

    verify_every=1 checks every encoded row against HF's chat API. Larger values
    check the first row and a deterministic hash sample. Cache hits retain their
    verification status; requesting full verification upgrades unverified hits.
    No sequence is truncated and no row is marked suitable for SFT or RL.
    """
    if min(max_length, batch_size, verify_every, batch_chars) < 1:
        raise ValueError("Lengths, batch size and verification interval must be positive")
    source, output, cache = map(lambda p: Path(p).resolve(), (source, output, cache))
    rejects = output.with_suffix(output.suffix + ".rejected.jsonl")
    manifest = output.with_suffix(output.suffix + ".manifest.json")
    if len({source, output, cache, rejects, manifest}) != 5:
        raise ValueError("Source, output, cache and sidecars must be distinct")
    output.parent.mkdir(parents=True, exist_ok=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    before = source.stat()
    source_hash = hashlib.sha256()
    started = time.perf_counter()
    counters = Counter()
    reasons = Counter()
    temporaries: list[Path] = []
    connection = sqlite3.connect(cache)
    try:
        connection.execute("CREATE TABLE IF NOT EXISTS token_cache (key TEXT PRIMARY KEY, ids TEXT NOT NULL, checksum TEXT NOT NULL, verified INTEGER NOT NULL)")
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as dest, \
                tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as rejected:
            temporaries.extend([Path(dest.name), Path(rejected.name)])
            batch = []
            buffered_chars = 0

            def flush():
                if not batch:
                    return
                missing = [item for item in batch if item["ids"] is None]
                if missing:
                    encoded = encoder.encode([item["text"] for item in missing])
                    if len(encoded) != len(missing):
                        raise RuntimeError("Encoder returned the wrong batch size")
                    for item, ids in zip(missing, encoded):
                        item["ids"] = ids
                for item in batch:
                    ids = item["ids"]
                    if not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids):
                        raise RuntimeError("Invalid token IDs from backend/cache")
                    if item["check"] and not item["verified"]:
                        if ids != encoder.chat_ids(item["rendering"]):
                            raise RuntimeError("Chat token-ID parity mismatch; no output published")
                        item["verified"] = True
                        counters["parity_checked_now"] += 1
                    serialized = canonical_json(ids)
                    connection.execute("INSERT OR REPLACE INTO token_cache VALUES (?, ?, ?, ?)",
                                       (item["key"], serialized, hashlib.sha256(serialized.encode()).hexdigest(), int(item["verified"])))
                    row = item["row"]
                    counters["rows_parity_verified"] += int(item["verified"])
                    if len(ids) > max_length:
                        reasons["over_length"] += 1
                        rejected.write(canonical_json({"line": item["line"], "row_id": row["row_id"],
                                                       "reason": "over_length", "tokens": len(ids)}) + "\n")
                        continue
                    if not ids:
                        raise RuntimeError("Empty encoded sequence")
                    artifact = {
                        "row_id": row["row_id"], "source": row["source"], "provenance": row["provenance"],
                        "episode_id": row["episode"]["episode_id"],
                        "normalization": row["normalization"],
                        "input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * len(ids),
                        "tokenization": {"version": TOKENIZATION_VERSION, "fingerprint": encoder.fingerprint,
                                         "rendered_sha256": item["text_hash"], "parity_verified": item["verified"],
                                         "purpose": "inspection_calibration", "training_ready": False,
                                         "tool_schema_captured": item["rendering"]["tools"] is not None},
                    }
                    dest.write(canonical_json(artifact) + "\n")
                    counters["rows_written"] += 1
                    counters["tokens_written"] += len(ids)
                connection.commit()
                batch.clear()

            with source.open("rb") as stream:
                for line_number, raw in enumerate(stream, 1):
                    source_hash.update(raw)
                    if not raw.strip():
                        continue
                    counters["rows_seen"] += 1
                    row = None
                    try:
                        row = json.loads(raw)
                        if not isinstance(row, dict):
                            raise ProjectionError("non_object_record")
                        text, rendering = encoder.render(row)
                    except (ProjectionError, KeyError, TypeError, json.JSONDecodeError) as exc:
                        reason = str(exc) if isinstance(exc, ProjectionError) else "invalid_normalized_record"
                        reasons[reason] += 1
                        rejected.write(canonical_json({"line": line_number,
                                                       "row_id": row.get("row_id") if isinstance(row, dict) else None,
                                                       "reason": reason}) + "\n")
                        continue
                    text_hash = hashlib.sha256(text.encode()).hexdigest()
                    key = content_sha256([encoder.fingerprint, text_hash])
                    saved = connection.execute("SELECT ids, checksum, verified FROM token_cache WHERE key=?", (key,)).fetchone()
                    ids, verified = None, False
                    if saved is not None:
                        if hashlib.sha256(saved[0].encode()).hexdigest() != saved[1]:
                            raise RuntimeError("Token cache checksum mismatch")
                        ids, verified = json.loads(saved[0]), bool(saved[2])
                        counters["cache_hits"] += 1
                    check = counters["rows_rendered"] == 0 or int(text_hash[:16], 16) % verify_every == 0
                    counters["rows_rendered"] += 1
                    if batch and buffered_chars + len(text) > batch_chars:
                        flush()
                        buffered_chars = 0
                    batch.append(dict(row=row, text=text, rendering=rendering, text_hash=text_hash,
                                      key=key, ids=ids, verified=verified, check=check, line=line_number))
                    buffered_chars += len(text)
                    if len(batch) >= batch_size:
                        flush()
                        buffered_chars = 0
                flush()
            after = source.stat()
            if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
                raise RuntimeError("Input changed during tokenization; no output published")
        report = {"version": TOKENIZATION_VERSION, "source": str(source), "source_sha256": source_hash.hexdigest(),
                  "output": str(output), "output_sha256": file_sha256(temporaries[0]),
                  "rejected_sha256": file_sha256(temporaries[1]), "tokenizer": encoder.identity,
                  "fingerprint": encoder.fingerprint, "max_length": max_length,
                  "verify_every": verify_every, "counts": dict(counters), "rejections": dict(reasons),
                  "elapsed_seconds": time.perf_counter() - started,
                  "purpose": "inspection_calibration", "training_ready": False}
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as sidecar:
            temporaries.append(Path(sidecar.name))
            sidecar.write(canonical_json(report) + "\n")
        # Consumers must verify the manifest's hashes. Publication is atomic per
        # file; a crash between replacements cannot masquerade as a valid set.
        for temp, target in zip(temporaries, (output, rejects, manifest)):
            os.replace(temp, target)
        return report
    finally:
        connection.close()
        for temp in temporaries:
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--revision", help="Pin the tokenizer revision when loading from Hugging Face")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--backend", choices=("hf", "gigatoken"), default="hf")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=32768)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--batch-chars", type=int, default=2_000_000, help="Batch character budget; one complete episode may exceed it")
    parser.add_argument("--verify-every", type=int, default=1)
    parser.add_argument("--template-kwargs", default="{}", help="JSON model-template options; identity is recorded")
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision,
                                              local_files_only=args.local_files_only,
                                              trust_remote_code=False)
    kwargs = _strict_json_object(args.template_kwargs)
    engine = Encoder(tokenizer, backend=args.backend, template_kwargs=kwargs)
    report = tokenize_file(args.source, args.output, engine, cache=args.cache,
                           max_length=args.max_length, batch_size=args.batch_size, verify_every=args.verify_every,
                           batch_chars=args.batch_chars)
    print(json.dumps({key: report[key] for key in ("output", "counts", "rejections", "elapsed_seconds")}, indent=2))
    if report["counts"].get("rows_written", 0) == 0:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
