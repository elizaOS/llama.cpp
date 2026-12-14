"""Thin ctypes wrapper for libelizainference ABI v22 local PII routing & NER."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


ELIZA_OK = 0
ELIZA_CLASSIFY_ACT_NONE = 0
ELIZA_CLASSIFY_ACT_SIGMOID = 1
ELIZA_CLASSIFY_ACT_SOFTMAX = 2


class ElizaPiiDetectConfig(ctypes.Structure):
    _fields_ = [
        ("threshold", ctypes.c_float),
        ("recall_first", ctypes.c_int32),
        ("window_tokens", ctypes.c_int32),
        ("window_overlap", ctypes.c_int32),
        ("merge_fragments", ctypes.c_int32),
        ("clean_spans", ctypes.c_int32),
    ]


class ElizaPiiSpanC(ctypes.Structure):
    _fields_ = [
        ("start_byte", ctypes.c_size_t),
        ("end_byte", ctypes.c_size_t),
        ("score", ctypes.c_float),
        ("label_id", ctypes.c_int32),
        ("label", ctypes.c_char_p),
        ("text", ctypes.c_char_p),
    ]


class ElizaPiiScanConfig(ctypes.Structure):
    _fields_ = [
        ("route_threshold", ctypes.c_float),
        ("route_window_tokens", ctypes.c_int32),
        ("route_window_overlap", ctypes.c_int32),
        ("bypass_non_latin", ctypes.c_int32),
        ("force_detect", ctypes.c_int32),
        ("detect", ElizaPiiDetectConfig),
    ]


class ElizaPiiScanResultC(ctypes.Structure):
    _fields_ = [
        ("routed_to_detector", ctypes.c_int32),
        ("bypassed_non_latin", ctypes.c_int32),
        ("route_scores", ctypes.POINTER(ctypes.c_float)),
        ("n_route_scores", ctypes.c_size_t),
        ("spans", ctypes.POINTER(ElizaPiiSpanC)),
        ("n_spans", ctypes.c_size_t),
    ]


@dataclass(frozen=True)
class PiiSpan:
    start_byte: int
    end_byte: int
    start_char: int
    end_char: int
    score: float
    label_id: int
    label: str
    text: str


@dataclass(frozen=True)
class PiiScanResult:
    routed_to_detector: bool
    bypassed_non_latin: bool
    route_scores: list[float]
    spans: list[PiiSpan]


def _byte_to_char_offsets(text: str, spans_raw: list[tuple[int, int, float, int, str, str]]) -> list[PiiSpan]:
    if not spans_raw:
        return []
    # Map UTF-8 byte offsets -> Python str codepoint indices once per text
    b = text.encode("utf-8")
    byte_to_char = [0] * (len(b) + 1)
    bi = 0
    for ci, ch in enumerate(text):
        n = len(ch.encode("utf-8"))
        for k in range(n):
            byte_to_char[bi + k] = ci
        bi += n
    byte_to_char[len(b)] = len(text)
    out: list[PiiSpan] = []
    for sb, eb, score, lid, label, stext in spans_raw:
        sc = byte_to_char[min(sb, len(b))]
        ec = byte_to_char[min(eb, len(b))]
        out.append(PiiSpan(sb, eb, sc, ec, score, lid, label, stext))
    return out


class ElizaPiiBridge:
    """In-process wrapper over `libelizainference.{dylib,so}` ABI v22."""

    def __init__(self, dylib_path: str | Path, bundle_dir: str | Path = "/tmp") -> None:
        self.dylib_path = Path(dylib_path)
        self.lib = ctypes.CDLL(str(self.dylib_path))
        self._bind()
        err = ctypes.c_char_p()
        self._ctx = self.lib.eliza_inference_create(str(bundle_dir).encode("utf-8"), ctypes.byref(err))
        if not self._ctx:
            msg = self._take_err(err)
            raise RuntimeError(f"eliza_inference_create failed: {msg}")

    def _bind(self) -> None:
        lib = self.lib
        lib.eliza_inference_abi_version.argtypes = []
        lib.eliza_inference_abi_version.restype = ctypes.c_char_p

        lib.eliza_inference_create.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p)]
        lib.eliza_inference_create.restype = ctypes.c_void_p

        lib.eliza_inference_destroy.argtypes = [ctypes.c_void_p]
        lib.eliza_inference_destroy.restype = None

        lib.eliza_inference_free_string.argtypes = [ctypes.c_void_p]
        lib.eliza_inference_free_string.restype = None

        lib.eliza_inference_pii_supported.argtypes = []
        lib.eliza_inference_pii_supported.restype = ctypes.c_int

        lib.eliza_inference_pii_load.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_char_p),
        ]
        lib.eliza_inference_pii_load.restype = ctypes.c_int

        lib.eliza_inference_pii_unload.argtypes = [ctypes.c_void_p]
        lib.eliza_inference_pii_unload.restype = None

        lib.eliza_inference_classify.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_char_p),
        ]
        lib.eliza_inference_classify.restype = ctypes.c_int

        lib.eliza_inference_pii_route.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_char_p),
        ]
        lib.eliza_inference_pii_route.restype = ctypes.c_int

        lib.eliza_inference_pii_route_ids.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_char_p),
        ]
        lib.eliza_inference_pii_route_ids.restype = ctypes.c_int

        lib.eliza_inference_pii_detect_logits.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_char_p),
        ]
        lib.eliza_inference_pii_detect_logits.restype = ctypes.c_int

        lib.eliza_inference_pii_detect.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ElizaPiiDetectConfig),
            ctypes.POINTER(ctypes.POINTER(ElizaPiiSpanC)),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_char_p),
        ]
        lib.eliza_inference_pii_detect.restype = ctypes.c_int

        lib.eliza_inference_pii_free_spans.argtypes = [ctypes.POINTER(ElizaPiiSpanC), ctypes.c_size_t]
        lib.eliza_inference_pii_free_spans.restype = None

        lib.eliza_inference_pii_scan.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ElizaPiiScanConfig),
            ctypes.POINTER(ElizaPiiScanResultC),
            ctypes.POINTER(ctypes.c_char_p),
        ]
        lib.eliza_inference_pii_scan.restype = ctypes.c_int

        lib.eliza_inference_pii_free_scan_result.argtypes = [ctypes.POINTER(ElizaPiiScanResultC)]
        lib.eliza_inference_pii_free_scan_result.restype = None

        if hasattr(lib, "eliza_inference_pii_detect_batch"):
            lib.eliza_inference_pii_detect_batch.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.c_size_t,
                ctypes.POINTER(ElizaPiiDetectConfig),
                ctypes.POINTER(ctypes.POINTER(ctypes.POINTER(ElizaPiiSpanC))),
                ctypes.POINTER(ctypes.POINTER(ctypes.c_size_t)),
                ctypes.POINTER(ctypes.c_char_p),
            ]
            lib.eliza_inference_pii_detect_batch.restype = ctypes.c_int

            lib.eliza_inference_pii_free_batch_spans.argtypes = [
                ctypes.POINTER(ctypes.POINTER(ElizaPiiSpanC)),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.c_size_t,
            ]
            lib.eliza_inference_pii_free_batch_spans.restype = None

        if hasattr(lib, "eliza_inference_pii_scan_batch"):
            lib.eliza_inference_pii_scan_batch.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.c_size_t,
                ctypes.POINTER(ElizaPiiScanConfig),
                ctypes.POINTER(ctypes.POINTER(ElizaPiiScanResultC)),
                ctypes.POINTER(ctypes.c_char_p),
            ]
            lib.eliza_inference_pii_scan_batch.restype = ctypes.c_int

            lib.eliza_inference_pii_free_scan_results.argtypes = [
                ctypes.POINTER(ElizaPiiScanResultC),
                ctypes.c_size_t,
            ]
            lib.eliza_inference_pii_free_scan_results.restype = None

    def _take_err(self, err: ctypes.c_char_p) -> str:
        if not err.value:
            return ""
        msg = err.value.decode("utf-8", errors="replace")
        # c_char_p holds the pointer value; convert via cast for free
        self.lib.eliza_inference_free_string(ctypes.cast(err, ctypes.c_void_p))
        return msg

    @property
    def abi_version(self) -> str:
        return self.lib.eliza_inference_abi_version().decode("utf-8")

    @property
    def pii_supported(self) -> bool:
        return bool(self.lib.eliza_inference_pii_supported())

    def load(
        self,
        router_gguf: str | Path | None = None,
        detector_gguf: str | Path | None = None,
        n_gpu_layers: int = -1,
    ) -> None:
        err = ctypes.c_char_p()
        r_arg = str(router_gguf).encode("utf-8") if router_gguf else None
        d_arg = str(detector_gguf).encode("utf-8") if detector_gguf else None
        rc = self.lib.eliza_inference_pii_load(self._ctx, r_arg, d_arg, n_gpu_layers, ctypes.byref(err))
        if rc != ELIZA_OK:
            raise RuntimeError(f"eliza_inference_pii_load rc={rc}: {self._take_err(err)}")

    def unload(self) -> None:
        if self._ctx:
            self.lib.eliza_inference_pii_unload(self._ctx)

    def close(self) -> None:
        if self._ctx:
            self.lib.eliza_inference_destroy(self._ctx)
            self._ctx = None

    def __del__(self) -> None:
        self.close()

    def route(
        self,
        text: str,
        window_tokens: int = 128,
        window_overlap: int = 32,
        apply_sigmoid: bool = True,
        max_classes: int = 32,
    ) -> list[float]:
        b = text.encode("utf-8")
        buf = (ctypes.c_float * max_classes)()
        n_cls = ctypes.c_int(0)
        err = ctypes.c_char_p()
        rc = self.lib.eliza_inference_pii_route(
            self._ctx,
            b,
            len(b),
            window_tokens,
            window_overlap,
            1 if apply_sigmoid else 0,
            buf,
            max_classes,
            ctypes.byref(n_cls),
            ctypes.byref(err),
        )
        if rc != ELIZA_OK:
            raise RuntimeError(f"eliza_inference_pii_route rc={rc}: {self._take_err(err)}")
        return [float(buf[i]) for i in range(n_cls.value)]

    def route_ids(self, token_ids: Sequence[int], apply_sigmoid: bool = False, max_classes: int = 32) -> list[float]:
        n = len(token_ids)
        arr = (ctypes.c_int32 * n)(*token_ids)
        buf = (ctypes.c_float * max_classes)()
        n_cls = ctypes.c_int(0)
        err = ctypes.c_char_p()
        rc = self.lib.eliza_inference_pii_route_ids(
            self._ctx, arr, n, 1 if apply_sigmoid else 0, buf, max_classes, ctypes.byref(n_cls), ctypes.byref(err)
        )
        if rc != ELIZA_OK:
            raise RuntimeError(f"eliza_inference_pii_route_ids rc={rc}: {self._take_err(err)}")
        return [float(buf[i]) for i in range(n_cls.value)]

    def detect_logits(self, token_ids: Sequence[int], n_classes_hint: int = 81) -> tuple[list[float], int]:
        n = len(token_ids)
        arr = (ctypes.c_int32 * n)(*token_ids)
        cap = n * n_classes_hint
        buf = (ctypes.c_float * cap)()
        n_cls = ctypes.c_int(0)
        err = ctypes.c_char_p()
        rc = self.lib.eliza_inference_pii_detect_logits(
            self._ctx, arr, n, buf, cap, ctypes.byref(n_cls), ctypes.byref(err)
        )
        if rc != ELIZA_OK:
            raise RuntimeError(f"eliza_inference_pii_detect_logits rc={rc}: {self._take_err(err)}")
        total = n * n_cls.value
        return [float(buf[i]) for i in range(total)], n_cls.value

    def detect(
        self,
        text: str,
        *,
        threshold: float = 0.5,
        recall_first: bool = False,
        window_tokens: int = 480,
        window_overlap: int = 64,
        merge_fragments: bool = True,
        clean_spans: bool = True,
    ) -> list[PiiSpan]:
        b = text.encode("utf-8")
        cfg = ElizaPiiDetectConfig(
            threshold=threshold,
            recall_first=1 if recall_first else 0,
            window_tokens=window_tokens,
            window_overlap=window_overlap,
            merge_fragments=1 if merge_fragments else 0,
            clean_spans=1 if clean_spans else 0,
        )
        spans_ptr = ctypes.POINTER(ElizaPiiSpanC)()
        n_spans = ctypes.c_size_t(0)
        err = ctypes.c_char_p()
        rc = self.lib.eliza_inference_pii_detect(
            self._ctx, b, len(b), ctypes.byref(cfg), ctypes.byref(spans_ptr), ctypes.byref(n_spans), ctypes.byref(err)
        )
        if rc != ELIZA_OK:
            raise RuntimeError(f"eliza_inference_pii_detect rc={rc}: {self._take_err(err)}")
        try:
            raw = []
            for i in range(n_spans.value):
                s = spans_ptr[i]
                raw.append((
                    int(s.start_byte),
                    int(s.end_byte),
                    float(s.score),
                    int(s.label_id),
                    s.label.decode("utf-8") if s.label else "",
                    s.text.decode("utf-8", errors="replace") if s.text else "",
                ))
            return _byte_to_char_offsets(text, raw)
        finally:
            if spans_ptr:
                self.lib.eliza_inference_pii_free_spans(spans_ptr, n_spans.value)

    def scan(
        self,
        text: str,
        *,
        route_threshold: float = 0.5,
        route_window_tokens: int = 128,
        route_window_overlap: int = 32,
        bypass_non_latin: bool = True,
        force_detect: bool = False,
        threshold: float = 0.5,
        recall_first: bool = False,
        window_tokens: int = 480,
        window_overlap: int = 64,
        merge_fragments: bool = True,
        clean_spans: bool = True,
    ) -> PiiScanResult:
        b = text.encode("utf-8")
        cfg = ElizaPiiScanConfig(
            route_threshold=route_threshold,
            route_window_tokens=route_window_tokens,
            route_window_overlap=route_window_overlap,
            bypass_non_latin=1 if bypass_non_latin else 0,
            force_detect=1 if force_detect else 0,
            detect=ElizaPiiDetectConfig(
                threshold=threshold,
                recall_first=1 if recall_first else 0,
                window_tokens=window_tokens,
                window_overlap=window_overlap,
                merge_fragments=1 if merge_fragments else 0,
                clean_spans=1 if clean_spans else 0,
            ),
        )
        res = ElizaPiiScanResultC()
        err = ctypes.c_char_p()
        rc = self.lib.eliza_inference_pii_scan(self._ctx, b, len(b), ctypes.byref(cfg), ctypes.byref(res), ctypes.byref(err))
        if rc != ELIZA_OK:
            raise RuntimeError(f"eliza_inference_pii_scan rc={rc}: {self._take_err(err)}")
        try:
            r_scores = [float(res.route_scores[i]) for i in range(res.n_route_scores)] if res.route_scores else []
            raw = []
            for i in range(res.n_spans):
                s = res.spans[i]
                raw.append((
                    int(s.start_byte),
                    int(s.end_byte),
                    float(s.score),
                    int(s.label_id),
                    s.label.decode("utf-8") if s.label else "",
                    s.text.decode("utf-8", errors="replace") if s.text else "",
                ))
            return PiiScanResult(
                routed_to_detector=bool(res.routed_to_detector),
                bypassed_non_latin=bool(res.bypassed_non_latin),
                route_scores=r_scores,
                spans=_byte_to_char_offsets(text, raw),
            )
        finally:
            self.lib.eliza_inference_pii_free_scan_result(ctypes.byref(res))

    def detect_batch(
        self,
        texts: Sequence[str],
        *,
        threshold: float = 0.5,
        recall_first: bool = False,
        window_tokens: int = 480,
        window_overlap: int = 64,
        merge_fragments: bool = True,
        clean_spans: bool = True,
    ) -> list[list[PiiSpan]]:
        n = len(texts)
        if n == 0:
            return []
        encoded = [t.encode("utf-8") for t in texts]
        c_texts = (ctypes.c_char_p * n)(*encoded)
        c_lens = (ctypes.c_size_t * n)(*[len(b) for b in encoded])
        cfg = ElizaPiiDetectConfig(
            threshold=threshold,
            recall_first=1 if recall_first else 0,
            window_tokens=window_tokens,
            window_overlap=window_overlap,
            merge_fragments=1 if merge_fragments else 0,
            clean_spans=1 if clean_spans else 0,
        )
        spans_per_text = ctypes.POINTER(ctypes.POINTER(ElizaPiiSpanC))()
        n_spans_per_text = ctypes.POINTER(ctypes.c_size_t)()
        err = ctypes.c_char_p()
        rc = self.lib.eliza_inference_pii_detect_batch(
            self._ctx,
            c_texts,
            c_lens,
            n,
            ctypes.byref(cfg),
            ctypes.byref(spans_per_text),
            ctypes.byref(n_spans_per_text),
            ctypes.byref(err),
        )
        if rc != ELIZA_OK:
            raise RuntimeError(f"eliza_inference_pii_detect_batch rc={rc}: {self._take_err(err)}")
        try:
            out: list[list[PiiSpan]] = []
            for idx in range(n):
                cnt = int(n_spans_per_text[idx])
                arr = spans_per_text[idx]
                raw = []
                for j in range(cnt):
                    s = arr[j]
                    raw.append((
                        int(s.start_byte),
                        int(s.end_byte),
                        float(s.score),
                        int(s.label_id),
                        s.label.decode("utf-8") if s.label else "",
                        s.text.decode("utf-8", errors="replace") if s.text else "",
                    ))
                out.append(_byte_to_char_offsets(texts[idx], raw))
            return out
        finally:
            self.lib.eliza_inference_pii_free_batch_spans(spans_per_text, n_spans_per_text, n)

    def scan_batch(
        self,
        texts: Sequence[str],
        *,
        route_threshold: float = 0.5,
        route_window_tokens: int = 128,
        route_window_overlap: int = 32,
        bypass_non_latin: bool = True,
        force_detect: bool = False,
        threshold: float = 0.5,
        recall_first: bool = False,
        window_tokens: int = 480,
        window_overlap: int = 64,
        merge_fragments: bool = True,
        clean_spans: bool = True,
    ) -> list[PiiScanResult]:
        n = len(texts)
        if n == 0:
            return []
        encoded = [t.encode("utf-8") for t in texts]
        c_texts = (ctypes.c_char_p * n)(*encoded)
        c_lens = (ctypes.c_size_t * n)(*[len(b) for b in encoded])
        cfg = ElizaPiiScanConfig(
            route_threshold=route_threshold,
            route_window_tokens=route_window_tokens,
            route_window_overlap=route_window_overlap,
            bypass_non_latin=1 if bypass_non_latin else 0,
            force_detect=1 if force_detect else 0,
            detect=ElizaPiiDetectConfig(
                threshold=threshold,
                recall_first=1 if recall_first else 0,
                window_tokens=window_tokens,
                window_overlap=window_overlap,
                merge_fragments=1 if merge_fragments else 0,
                clean_spans=1 if clean_spans else 0,
            ),
        )
        res_ptr = ctypes.POINTER(ElizaPiiScanResultC)()
        err = ctypes.c_char_p()
        rc = self.lib.eliza_inference_pii_scan_batch(
            self._ctx, c_texts, c_lens, n, ctypes.byref(cfg), ctypes.byref(res_ptr), ctypes.byref(err)
        )
        if rc != ELIZA_OK:
            raise RuntimeError(f"eliza_inference_pii_scan_batch rc={rc}: {self._take_err(err)}")
        try:
            out: list[PiiScanResult] = []
            for idx in range(n):
                res = res_ptr[idx]
                r_scores = [float(res.route_scores[i]) for i in range(res.n_route_scores)] if res.route_scores else []
                raw = []
                for j in range(res.n_spans):
                    s = res.spans[j]
                    raw.append((
                        int(s.start_byte),
                        int(s.end_byte),
                        float(s.score),
                        int(s.label_id),
                        s.label.decode("utf-8") if s.label else "",
                        s.text.decode("utf-8", errors="replace") if s.text else "",
                    ))
                out.append(PiiScanResult(
                    routed_to_detector=bool(res.routed_to_detector),
                    bypassed_non_latin=bool(res.bypassed_non_latin),
                    route_scores=r_scores,
                    spans=_byte_to_char_offsets(texts[idx], raw),
                ))
            return out
        finally:
            self.lib.eliza_inference_pii_free_scan_results(res_ptr, n)
