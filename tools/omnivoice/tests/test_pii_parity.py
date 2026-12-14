#!/usr/bin/env python3
"""Numerical and span parity verification for libelizainference ABI v22 PII FFI
against PyTorch/ONNX golden_logits.json."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from eliza_pii_ffi import ElizaPiiBridge


ROUTER_LABELS = ["REGEX", "ADDRESS", "NER", "TEMPORAL"]


def check_router(bridge: ElizaPiiBridge, gguf_path: Path, golden: dict, n_gpu_layers: int, label: str) -> dict:
    bridge.load(router_gguf=gguf_path, n_gpu_layers=n_gpu_layers)
    max_logit_diff = 0.0
    max_prob_diff = 0.0
    max_text_prob_diff = 0.0
    per_case = {}
    for case in golden["cases"]:
        cid = case["case_id"]
        text = case["text"]
        r128 = case["bert_tiny_pii_router"]["ctx_128"]
        case_logit_diff = 0.0
        case_prob_diff = 0.0
        for w in r128["windows"]:
            got_logits = np.array(bridge.route_ids(w["input_ids"], apply_sigmoid=False), dtype=np.float32)
            ref_logits = np.array(w["raw_logits"], dtype=np.float32)
            got_probs = np.array(bridge.route_ids(w["input_ids"], apply_sigmoid=True), dtype=np.float32)
            ref_probs = np.array(w["sigmoid_probs"], dtype=np.float32)
            case_logit_diff = max(case_logit_diff, float(np.abs(got_logits - ref_logits).max()))
            case_prob_diff = max(case_prob_diff, float(np.abs(got_probs - ref_probs).max()))

        # Text-level windowed route (ctx=128)
        got_text_probs = np.array(bridge.route(text, window_tokens=128, window_overlap=32, apply_sigmoid=True), dtype=np.float32)
        ref_text_probs = np.array([r128["label_probs"][k] for k in ROUTER_LABELS], dtype=np.float32)
        text_prob_diff = float(np.abs(got_text_probs - ref_text_probs).max())

        max_logit_diff = max(max_logit_diff, case_logit_diff)
        max_prob_diff = max(max_prob_diff, case_prob_diff)
        max_text_prob_diff = max(max_text_prob_diff, text_prob_diff)
        per_case[cid] = {
            "id_max_logit_diff": round(case_logit_diff, 6),
            "id_max_prob_diff": round(case_prob_diff, 6),
            "text_max_prob_diff": round(text_prob_diff, 6),
        }
    print(
        f"[ROUTER {label} gpu={n_gpu_layers}] "
        f"id_max_logit_diff={max_logit_diff:.2e} id_max_prob_diff={max_prob_diff:.2e} "
        f"text_max_prob_diff={max_text_prob_diff:.2e}"
    )
    return {
        "label": label,
        "n_gpu_layers": n_gpu_layers,
        "id_max_logit_diff": max_logit_diff,
        "id_max_prob_diff": max_prob_diff,
        "text_max_prob_diff": max_text_prob_diff,
        "per_case": per_case,
    }


def check_detector(bridge: ElizaPiiBridge, gguf_path: Path, golden: dict, n_gpu_layers: int, label: str) -> dict:
    bridge.load(detector_gguf=gguf_path, n_gpu_layers=n_gpu_layers)
    max_logit_diff = 0.0
    total_tokens = 0
    argmax_matches = 0
    span_exact_cases = 0
    span_total_ref = 0
    span_total_matched = 0
    per_case = {}

    for case in golden["cases"]:
        cid = case["case_id"]
        text = case["text"]
        nym = case["nym_pii_multilingual_small"]
        case_max_diff = 0.0
        case_toks = 0
        case_agree = 0
        for w in nym["windows"]:
            ids = w["input_ids"]
            raw, n_cls = bridge.detect_logits(ids, n_classes_hint=81)
            got = np.array(raw, dtype=np.float32).reshape(len(ids), n_cls)
            ref = np.array(w["raw_logits_fp32"], dtype=np.float32)
            diff = float(np.abs(got - ref).max())
            case_max_diff = max(case_max_diff, diff)
            got_arg = got.argmax(axis=-1)
            ref_arg = np.array(w["argmax_ids"], dtype=np.int64)
            case_toks += len(ids)
            case_agree += int((got_arg == ref_arg).sum())

        max_logit_diff = max(max_logit_diff, case_max_diff)
        total_tokens += case_toks
        argmax_matches += case_agree

        # Text-level span parity (clean_spans=False to match decoded_spans_raw)
        got_spans = bridge.detect(
            text,
            threshold=0.50,
            recall_first=False,
            window_tokens=480,
            window_overlap=64,
            merge_fragments=True,
            clean_spans=False,
        )
        ref_spans = nym["decoded_spans_raw"]["fp32_argmax_0.50"]
        got_set = {(s.start_byte, s.end_byte, s.label) for s in got_spans}
        ref_set = {(s["byte_start"], s["byte_end"], s["label"]) for s in ref_spans}
        # Also compare trimmed text/label pairs in case of leading/trailing whitespace differences
        got_trim = {(s.text.strip(), s.label) for s in got_spans}
        ref_trim = {(s["text"].strip(), s["label"]) for s in ref_spans}
        matched = len(got_set & ref_set)
        span_total_ref += len(ref_set)
        span_total_matched += matched
        if got_set == ref_set:
            span_exact_cases += 1

        # Verify every emitted span slice matches text UTF-8 bytes exactly
        b = text.encode("utf-8")
        for s in got_spans:
            assert b[s.start_byte:s.end_byte].decode("utf-8") == s.text, f"UTF-8 slice mismatch in {cid}: {s}"
            assert text[s.start_char:s.end_char] == s.text, f"Char offset mismatch in {cid}: {s}"

        per_case[cid] = {
            "max_logit_diff": round(case_max_diff, 6),
            "argmax_agree": f"{case_agree}/{case_toks}",
            "spans_got": len(got_spans),
            "spans_ref": len(ref_spans),
            "byte_exact_match": f"{matched}/{len(ref_set)}",
            "trim_text_exact": got_trim == ref_trim,
            "missing_byte_spans": sorted(list(ref_set - got_set))[:5],
            "extra_byte_spans": sorted(list(got_set - ref_set))[:5],
        }

    agree_pct = 100.0 * argmax_matches / max(total_tokens, 1)
    print(
        f"[NYM {label} gpu={n_gpu_layers}] "
        f"max_logit_diff={max_logit_diff:.2e} argmax={argmax_matches}/{total_tokens} ({agree_pct:.2f}%) "
        f"byte_exact_spans={span_total_matched}/{span_total_ref} exact_cases={span_exact_cases}/{len(golden['cases'])}"
    )
    return {
        "label": label,
        "n_gpu_layers": n_gpu_layers,
        "max_logit_diff": max_logit_diff,
        "argmax_matches": argmax_matches,
        "total_tokens": total_tokens,
        "argmax_agreement": agree_pct / 100.0,
        "byte_exact_spans_matched": span_total_matched,
        "byte_exact_spans_ref": span_total_ref,
        "exact_cases": span_exact_cases,
        "per_case": per_case,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dylib", type=Path, required=True)
    ap.add_argument("--gguf-dir", type=Path, required=True)
    ap.add_argument("--golden", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    golden = json.loads(args.golden.read_text(encoding="utf-8"))
    bridge = ElizaPiiBridge(args.dylib)
    print(f"Loaded {args.dylib} | ABI v{bridge.abi_version} | pii_supported={bridge.pii_supported}")
    assert int(bridge.abi_version) >= 22, f"expected ABI >= 22, got {bridge.abi_version}"
    assert bridge.pii_supported

    results = {"abi_version": bridge.abi_version, "router": [], "detector": [], "scan_smoke": {}}

    for name in ["bert-tiny-pii-router-f16.gguf", "bert-tiny-pii-router-q8_0.gguf"]:
        p = args.gguf_dir / name
        if p.is_file():
            for gpu in (0, 99):
                results["router"].append(check_router(bridge, p, golden, gpu, name))

    for name in [
        "nym-pii-multilingual-small-f32.gguf",
        "nym-pii-multilingual-small-f16.gguf",
        "nym-pii-multilingual-small-q8_0-emb-f16-body.gguf",
        "nym-pii-multilingual-small-q8_0.gguf",
    ]:
        p = args.gguf_dir / name
        if p.is_file():
            for gpu in (0, 99):
                results["detector"].append(check_detector(bridge, p, golden, gpu, name))

    # Combined scan smoke test (router + non-Latin bypass + NER detector)
    r_p = args.gguf_dir / "bert-tiny-pii-router-q8_0.gguf"
    d_p = args.gguf_dir / "nym-pii-multilingual-small-f16.gguf"
    if r_p.is_file() and d_p.is_file():
        bridge.load(router_gguf=r_p, detector_gguf=d_p, n_gpu_layers=99)
        for case in golden["cases"]:
            res = bridge.scan(
                case["text"],
                route_threshold=0.5,
                bypass_non_latin=True,
                threshold=0.25,
                recall_first=True,
            )
            results["scan_smoke"][case["case_id"]] = {
                "routed": res.routed_to_detector,
                "bypassed_non_latin": res.bypassed_non_latin,
                "n_spans": len(res.spans),
                "route_scores": [round(x, 4) for x in res.route_scores],
            }
        print("Scan smoke test:", json.dumps(results["scan_smoke"], indent=2))

        # Regression test: 4-byte emoji, ZWJ emoji, combining marks, literal <0xF0>, JSON escapes, empty
        base = "Contact Dr. Priya Okafor (SSN 123-45-6789, email priya.okafor@acme.org) or 佐藤花子 in 東京; API key sk-live-998877665544."
        for prefix in ("", "🚀 ", "🚀🔥👨\u200d👩\u200d👧\u200d👦 ", "Cafe\u0301 <0xF0> "):
            t = prefix + base
            b_utf8 = t.encode("utf-8")
            p_bytes = len(prefix.encode("utf-8"))
            spans = bridge.detect(t, threshold=0.35, recall_first=True)
            for sp in spans:
                assert b_utf8[sp.start_byte:sp.end_byte].decode("utf-8") == sp.text
                assert t[sp.start_char:sp.end_char] == sp.text
            found = {(sp.label, sp.text, sp.start_byte - p_bytes, sp.end_byte - p_bytes) for sp in spans}
            for req in [
                ("GIVEN_NAME", "Priya", 12, 17),
                ("SURNAME", "Okafor", 18, 24),
                ("SSN", "123-45-6789", 30, 41),
                ("EMAIL", "priya.okafor@acme.org", 49, 70),
                ("CITY", "東京", 91, 97),
                ("API_KEY", "sk-live-998877665544", 107, 127),
            ]:
                assert req in found, f"Missing expected span {req} for prefix={prefix!r}; got {sorted(found)}"
        assert bridge.detect("", threshold=0.35, recall_first=True) == []
        assert bridge.detect("🚀🔥🎉", threshold=0.35, recall_first=True) == []
        print("Emoji / ZWJ / combining / literal-<0xF0> UTF-8 byte-offset regression tests PASSED!")

        # ABI v23 batch parity test: detect_batch and scan_batch must match single-text calls 1:1
        batch_inputs = [
            "",
            "🚀 " + base,
            "Clean technical question about TypeScript generics.",
            "佐藤花子 lives in 東京 and uses email hana@example.jp.",
            golden["cases"][0]["text"],
            golden["cases"][3]["text"],  # >512 tokens multi-window case
        ]
        single_det = [bridge.detect(t, threshold=0.35, recall_first=True) for t in batch_inputs]
        batched_det = bridge.detect_batch(batch_inputs, threshold=0.35, recall_first=True)
        assert len(batched_det) == len(single_det)
        for idx, (s_spans, b_spans) in enumerate(zip(single_det, batched_det)):
            s_key = [(x.start_byte, x.end_byte, x.label, x.text) for x in s_spans]
            b_key = [(x.start_byte, x.end_byte, x.label, x.text) for x in b_spans]
            assert b_key == s_key, f"detect_batch mismatch at {idx}: batch={b_key} vs single={s_key}"

        single_scan = [
            bridge.scan(t, route_threshold=0.5, bypass_non_latin=True, threshold=0.25, recall_first=True)
            for t in batch_inputs
        ]
        batched_scan = bridge.scan_batch(
            batch_inputs, route_threshold=0.5, bypass_non_latin=True, threshold=0.25, recall_first=True
        )
        assert len(batched_scan) == len(single_scan)
        for idx, (sr, br) in enumerate(zip(single_scan, batched_scan)):
            assert br.routed_to_detector == sr.routed_to_detector, f"scan_batch routed mismatch at {idx}"
            assert br.bypassed_non_latin == sr.bypassed_non_latin, f"scan_batch non_latin mismatch at {idx}"
            assert len(br.route_scores) == len(sr.route_scores)
            for a, b in zip(br.route_scores, sr.route_scores):
                assert abs(a - b) < 1e-2, f"scan_batch route_score diff at {idx}: {a} vs {b}"
            s_key = [(x.start_byte, x.end_byte, x.label, x.text) for x in sr.spans]
            b_key = [(x.start_byte, x.end_byte, x.label, x.text) for x in br.spans]
            assert b_key == s_key, f"scan_batch spans mismatch at {idx}: batch={b_key} vs single={s_key}"
        print("ABI v23 detect_batch / scan_batch exact 1:1 parity tests PASSED!")

    bridge.unload()
    bridge.close()

    if args.out_json:
        args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote parity report -> {args.out_json}")


if __name__ == "__main__":
    main()
