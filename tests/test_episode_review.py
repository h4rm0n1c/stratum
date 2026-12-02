"""Decision boundaries and evidence integrity before semantic judging."""
import importlib.util
import json
from pathlib import Path

import pytest

from stratum.data.episodes import build_episode, decision_windows, structural_evidence, iter_actor_context
from stratum.data.normalization import normalize_record
from stratum.data.episode_review import prepare_file, review_record, validate_file, validate_review


def call(identifier, name="Read", **arguments):
    return {"role": "assistant", "tool_calls": [{"id": identifier, "type": "function",
            "function": {"name": name, "arguments": arguments}}]}


def result(identifier, content="observed", **extra):
    return {"role": "tool", "tool_call_id": identifier, "content": content, **extra}


def episode(messages):
    return build_episode({"messages": messages}, source_kind="jsonl", source_id="fixture")


def normalized():
    return normalize_record({"messages": [{"role": "user", "content": "inspect x"},
                            call("a", path="x"), result("a", "  1: original source result\n")]},
                            source="fixture", source_kind="jsonl", source_id="fixture")


def annotation(review, quality="ordinary"):
    return {"quality": quality, "rationale": "Captured file inspection; outcome remains uncertain.",
            "evidence_event_ids": review["decision_windows"][0]["action_event_ids"],
            "reviewer": {"id": "fixture", "method": "human", "version": "1"}}


def test_translations_are_proposals_not_observed_actions():
    row = normalized()
    assert row["messages"][1]["tool_calls"][0]["function"]["name"] == "Read"
    assert row["messages"][2]["content"] == "  1: original source result\n"
    proposal = row["translation_proposals"][0]
    assert proposal["target"]["name"] == "exec_command"
    assert proposal["state"] == "proposed"
    assert "observation_equivalence" in proposal["unmet_obligations"]
    assert row["normalization"]["status"] == "needs_translation"
    assert not row["normalization"]["training_ready"]


@pytest.mark.parametrize("row", [
    {"messages": [call("a", path="x"), result("a")]},
    {"events": [{"row": {"message": {"role": "assistant", "content": [
        {"type": "tool_use", "id": "a", "name": "Read", "input": {"path": "x"}}]}}}]},
    {"codex_events": [{"type": "response_item", "payload": {
        "type": "function_call", "call_id": "a", "name": "read", "arguments": '{"path":"x"}'}}]},
    {"opencode_messages": [{"message": {"role": "assistant"}, "parts": [
        {"type": "tool", "callID": "a", "tool": "read", "state": {
            "input": {"path": "x"}, "output": "future observation", "status": "completed"}}]}]},
])
def test_event_payloads_resolve_exactly_to_source_pointers(row):
    built = build_episode(row, source_kind="fixture", source_id="1")
    assert built["events"]
    for event in built["events"]:
        source = row
        for key in event["source_pointer"].split("/")[1:]:
            source = source[int(key)] if isinstance(source, list) else source[key]
        assert event["payload"] == source
    assert not built["training_ready"]


def test_opencode_action_has_no_embedded_future_observation():
    row = {"opencode_messages": [{"message": {"role": "assistant"}, "parts": [
        {"type": "tool", "callID": "a", "tool": "read", "state": {
            "input": {"path": "x"}, "output": "secret future result"}}]}]}
    built = build_episode(row, source_kind="opencode", source_id="1")
    assert "secret future result" not in json.dumps(built["events"][0])
    assert built["events"][1]["observation"] == "secret future result"


def test_parallel_calls_share_pre_action_boundary():
    first = call("a", path="a")
    first["tool_calls"] += call("b", path="b")["tool_calls"]
    built = episode([{"role": "user", "content": "inspect"}, first, result("b"), result("a")])
    windows = decision_windows(built)
    assert len(windows) == 1
    assert windows[0]["actor_context_event_range"] == [0, 1]
    assert len(windows[0]["action_event_ids"]) == len(windows[0]["observation_event_ids"]) == 2
    assert not windows[0]["missing_result_action_ids"]
    assert windows[0]["observation_event_ids"] == [e["event_id"] for e in built["events"][-2:]]


def test_duplicate_call_ids_never_attach_results_to_arbitrary_occurrence():
    built = episode([call("a", path="a"), call("a", path="b"), result("a")])
    assert all("action_event_id" not in e for e in built["events"])
    assert {i["kind"] for i in built["issues"]} == {"duplicate_call_id", "unresolved_result_link"}
    assert all(w["missing_result_action_ids"] for w in decision_windows(built))


def test_missing_duplicate_and_premature_results_remain_explicit():
    built = episode([result("a"), call("a", path="a"), result("a"), result("a"), call("b", path="b")])
    assert {i["kind"] for i in built["issues"]} == {"unresolved_result_link", "duplicate_result"}
    assert decision_windows(built)[1]["missing_result_action_ids"]


def test_source_content_changes_invalidate_episode_and_decision_ids():
    before, after = episode([call("a", path="a")]), episode([call("a", path="b")])
    assert before["episode_id"] != after["episode_id"]
    assert decision_windows(before)[0]["decision_id"] != decision_windows(after)[0]["decision_id"]


@pytest.mark.parametrize("read_name,arguments", [("Read", {"path": "x", "cwd": "/p"}),
                                                 ("exec_command", {"cmd": "cat -- x", "workdir": "/p"})])
def test_ordered_evidence_uses_arguments_and_observations(read_name, arguments):
    built = episode([call("r", read_name, **arguments), result("r"),
                     call("w", "Edit", path="x", cwd="/p"), result("w"),
                     call("t", "exec_command", cmd="pytest", workdir="/p"), result("t")])
    evidence = structural_evidence(built)
    mutation = evidence["mutation_evidence"][0]
    assert mutation["prior_same_scope_reads"] == [built["events"][0]["event_id"]]
    assert mutation["candidate_followup_checks"] == [built["events"][4]["event_id"]]
    assert "score" not in evidence


@pytest.mark.parametrize("read_result", [None, result("r", is_error=True), result("r", status="error")])
def test_pending_or_failed_read_is_not_prior_read_evidence(read_result):
    messages = [call("r", path="x", cwd="/p")]
    if read_result:
        messages.append(read_result)
    messages.append(call("w", "Edit", path="x", cwd="/p"))
    assert structural_evidence(episode(messages))["mutation_evidence"][0]["prior_same_scope_reads"] == []


def test_scope_and_order_matter_and_checks_do_not_prove_success():
    built = episode([call("t", "exec_command", cmd="pytest"), result("t"),
                     call("r", path="x", cwd="/elsewhere"), result("r"),
                     call("w", "Edit", path="x", cwd="/p")])
    mutation = structural_evidence(built)["mutation_evidence"][0]
    assert mutation["prior_same_scope_reads"] == mutation["candidate_followup_checks"] == []


def test_same_tool_different_arguments_is_not_an_unchanged_retry():
    messages = [call("a", "exec_command", cmd="pytest"), result("a", is_error=True),
                call("b", "exec_command", cmd="cat x"), result("b", is_error=True),
                call("c", "exec_command", cmd="cat x")]
    evidence = structural_evidence(episode(messages))
    assert len(evidence["unchanged_calls_after_error"]) == 1
    messages.insert(-1, {"role": "user", "content": "Please repeat that command"})
    assert not structural_evidence(episode(messages))["unchanged_calls_after_error"]


@pytest.mark.parametrize("row", [{"opencode_messages": [{"message": None}]},
                                  {"messages": [{"role": []}]}, {"spans": []}])
def test_unsupported_shapes_remain_review_issues(row):
    built = build_episode(row, source_kind="fixture", source_id="1")
    assert built["issues"]
    assert not built["training_ready"]


def test_pending_reviews_are_valid_but_never_quality_or_training_certification():
    source = normalized()
    review = review_record(source)
    assert validate_review(review, source) == []
    assert review["review_state"] == "pending"
    assert not review["training_ready"]
    assert review["decision_windows"][0]["annotation"] is None


def test_judgments_require_evidence_and_reviewer_identity():
    source = normalized()
    review = review_record(source)
    review["decision_windows"][0]["annotation"] = annotation(review)
    assert validate_review(review, source) == []
    review["decision_windows"][0]["annotation"]["evidence_event_ids"] = ["invented"]
    assert "invalid evidence" in " ".join(validate_review(review, source))
    review["decision_windows"][0]["annotation"] = {"quality": "excellent"}
    assert len(validate_review(review, source)) >= 3


def test_uncertainty_can_abstain_and_unexecuted_corrections_cannot_be_verified():
    source = normalized()
    review = review_record(source)
    note = annotation(review, "uncertain")
    note["evidence_event_ids"] = []
    note["correction"] = {"status": "proposed", "text": "Inspect the environment first"}
    review["decision_windows"][0]["annotation"] = note
    assert validate_review(review, source) == []
    note["correction"]["status"] = "verified"
    assert "verification is not implemented" in " ".join(validate_review(review, source))


@pytest.mark.parametrize("change", ["boundary", "payload", "ready", "source"])
def test_review_cannot_modify_source_or_actor_boundaries(change):
    source = normalized()
    review = review_record(source)
    if change == "boundary":
        review["decision_windows"][0]["actor_context_event_range"][1] += 1
    elif change == "payload":
        review["episode"]["events"][0]["payload"] = "invented task"
    elif change == "ready":
        review["training_ready"] = True
    else:
        review["normalized_record_sha256"] = "different source"
    assert validate_review(review, source)


def test_rebuilding_review_detects_tampered_normalized_projection():
    source = normalized()
    source["episode"]["events"][0]["payload"] = "invented"
    with pytest.raises(ValueError, match="differs from source"):
        review_record(source)


def test_atomic_review_preparation_bounded_prefix_and_failure(tmp_path):
    source, output = tmp_path / "source.jsonl", tmp_path / "review.jsonl"
    source.write_text(json.dumps(normalized()) + "\n" + json.dumps(normalized()) + "\n")
    counts = prepare_file(source, output, limit=1)
    assert counts["episodes"] == counts["decisions"] == 1
    assert validate_file(source, output) == {"episodes": 1, "annotations": 0, "errors": []}
    before = output.read_bytes()
    source.write_text(json.dumps(normalized()) + "\n{}\n")
    with pytest.raises(KeyError):
        prepare_file(source, output)
    assert output.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))


def test_legacy_runner_cannot_score_keywords_or_launch_old_agent(monkeypatch):
    path = Path("/home/harri/magpie-failure-triples/run_pipeline.py")
    if not path.exists():
        pytest.skip("external Magpie checkout absent")
    spec = importlib.util.spec_from_file_location("magpie_pipeline_review_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(RuntimeError, match="Legacy extraction retired"):
        module.step_extract()
    monkeypatch.setattr(module, "_current_normalized_files", lambda: [])
    module.step_validate()
    assert "fluency_profile" not in path.read_text()


def test_preparation_preserves_annotations_and_can_extend_prefix(tmp_path):
    source, output = tmp_path / "source.jsonl", tmp_path / "review.jsonl"
    n = normalized()
    source.write_text(json.dumps(n) + "\n" + json.dumps(n) + "\n")
    prepare_file(source, output, limit=1)
    saved = json.loads(output.read_text())
    saved["decision_windows"][0]["annotation"] = annotation(saved)
    output.write_text(json.dumps(saved) + "\n")
    counts = prepare_file(source, output)
    assert counts["episodes"] == 2 and counts["annotations"] == 1
    assert json.loads(output.read_text().splitlines()[0]) == saved
    before = output.read_bytes()
    with pytest.raises(ValueError, match="truncate"):
        prepare_file(source, output, limit=1)
    assert output.read_bytes() == before
    n["source_record"]["messages"][0]["content"] = "different captured source"
    source.write_text(json.dumps(normalize_record(n["source_record"], source="fixture",
                      source_kind="jsonl", source_id="fixture")) + "\n")
    with pytest.raises(ValueError, match="existing review differs"):
        prepare_file(source, output)
    assert output.read_bytes() == before


def opencode_part(identifier, start, end, tool="read", **arguments):
    return {"type": "tool", "tool": tool, "callID": identifier, "state": {
        "input": arguments or {"filePath": "/p/x", "cwd": "/p"},
        "output": identifier + " observation", "status": "completed", "time": {"start": start, "end": end}}}


def test_opencode_parallel_results_are_evaluator_only():
    row = {"opencode_messages": [{"message": {"role": "user"}, "parts": [{"type": "text", "text": "inspect"}]},
        {"message": {"role": "assistant"}, "parts": [
            opencode_part("a", 10, 20), opencode_part("b", 11, 21, "edit")]}]}
    built = build_episode(row, source_kind="opencode", source_id="1")
    windows = decision_windows(built)
    assert len(windows) == 1 and len(windows[0]["action_event_ids"]) == 2
    assert list(iter_actor_context(built, windows[0])) == [built["events"][0]]
    assert len(windows[0]["observation_event_ids"]) == 2
    assert not structural_evidence(built)["mutation_evidence"][0]["prior_same_scope_reads"]


@pytest.mark.parametrize("start,end", [(11, 20), (20, 20), (21, None), (21, False)])
def test_cross_message_future_or_unknown_results_are_excluded(start, end):
    row = {"opencode_messages": [
        {"message": {"role": "assistant"}, "parts": [opencode_part("a", 10, end)]},
        {"message": {"role": "assistant"}, "parts": [opencode_part("b", start, 30)]}]}
    built = build_episode(row, source_kind="opencode", source_id="1")
    w = decision_windows(built)[1]
    assert w["actor_context_event_range"] is None
    assert built["events"][1] not in list(iter_actor_context(built, w))


def test_completed_prior_message_observation_is_retained():
    row = {"opencode_messages": [
        {"message": {"role": "assistant"}, "parts": [opencode_part("a", 10, 20)]},
        {"message": {"role": "assistant"}, "parts": [opencode_part("b", 21, 30)]}]}
    built = build_episode(row, source_kind="opencode", source_id="1")
    w = decision_windows(built)[1]
    assert w["actor_context_event_range"] is None
    assert built["events"][1] in list(iter_actor_context(built, w))


def test_decision_boundary_storage_scales_linearly_without_expanded_actor_prefixes():
    def encoded_windows(count):
        row = {"opencode_messages": [{"message": {"role": "assistant"}, "parts": [
            opencode_part(str(i), i * 10, i * 10 + 1)]} for i in range(count)]}
        return json.dumps(decision_windows(build_episode(row, source_kind="opencode", source_id="large")))
    small, large = encoded_windows(100), encoded_windows(200)
    assert len(large) < 2.1 * len(small)
