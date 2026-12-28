"""Align diarization speaker turns to MinusPod transcript segments and ad markers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .sidecar_client import DiarizationResult, DiarizationTurn


@dataclass(frozen=True)
class SpeakerWordRun:
    speaker: str | None
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class AlignedSegment:
    index: int
    start: float
    end: float
    text: str
    speaker: str | None
    speaker_overlap_ratio: float
    word_runs: list[SpeakerWordRun]
    has_mid_cue_switch: bool


@dataclass(frozen=True)
class SpeakerSummary:
    speaker_id: str
    raw_label: str
    total_seconds: float
    share: float
    turn_count: int
    first_seen: float
    last_seen: float
    sample_text: str


@dataclass(frozen=True)
class AdBoundaryCheck:
    ad_index: int
    category: str
    sponsor: str | None
    start: float
    end: float
    start_transition: str | None
    start_delta_s: float | None
    end_transition: str | None
    end_delta_s: float | None


def build_speaker_map(
    turns: list[DiarizationTurn],
    *,
    order: str = "duration",
) -> dict[str, str]:
    """Map raw speaker labels to compact S0, S1, ..., S10, ... IDs."""
    if order not in ("duration", "arrival"):
        raise ValueError(f"Unsupported speaker order {order!r}; expected 'duration' or 'arrival'")
    if not turns:
        return {}

    totals: dict[str, float] = {}
    first_seen: dict[str, float] = {}
    for turn in turns:
        dur = max(0.0, turn.end - turn.start)
        totals[turn.speaker] = totals.get(turn.speaker, 0.0) + dur
        if turn.speaker not in first_seen or turn.start < first_seen[turn.speaker]:
            first_seen[turn.speaker] = turn.start

    labels = list(totals.keys())
    if order == "duration":
        labels.sort(key=lambda lbl: (-totals[lbl], first_seen[lbl], lbl))
    else:
        labels.sort(key=lambda lbl: (first_seen[lbl], -totals[lbl], lbl))

    return {lbl: f"S{idx}" for idx, lbl in enumerate(labels)}


def _turn_overlap(start: float, end: float, turn: DiarizationTurn) -> float:
    return max(0.0, min(end, turn.end) - max(start, turn.start))


def _turn_distance(start: float, end: float, turn: DiarizationTurn) -> float:
    if turn.end < start:
        return start - turn.end
    if turn.start > end:
        return turn.start - end
    return 0.0


def _attribute_span(
    start: float,
    end: float,
    turns: list[DiarizationTurn],
    cursor: int,
    *,
    fallback_tolerance_s: float,
) -> tuple[str | None, float, int]:
    """Attribute [start, end] to a speaker using a monotonic cursor over sorted turns.

    Returns (speaker_id, overlap_ratio, updated_cursor).
    """
    if not turns:
        return None, 0.0, cursor

    n = len(turns)
    while cursor < n and turns[cursor].end <= start - fallback_tolerance_s:
        cursor += 1

    overlaps: dict[str, float] = {}
    i = cursor
    while i < n and turns[i].start < end:
        ov = _turn_overlap(start, end, turns[i])
        if ov > 0.0:
            spk = turns[i].speaker
            overlaps[spk] = overlaps.get(spk, 0.0) + ov
        i += 1

    dur = max(0.0, end - start)
    if overlaps:
        # Tie-break deterministically by speaker ID.
        best_spk, best_ov = max(overlaps.items(), key=lambda kv: (kv[1], kv[0]))
        ratio = (best_ov / dur) if dur > 0.0 else 1.0
        return best_spk, min(1.0, ratio), cursor

    # No overlap: fall back to nearest turn within tolerance_s.
    best_dist = fallback_tolerance_s + 1e-9
    nearest_spk: str | None = None
    j = max(0, cursor - 1)
    while j < n and turns[j].start <= end + fallback_tolerance_s:
        dist = _turn_distance(start, end, turns[j])
        if dist <= fallback_tolerance_s and dist < best_dist:
            best_dist = dist
            nearest_spk = turns[j].speaker
        j += 1

    return nearest_spk, 0.0, cursor


def _valid_words(segment: dict[str, Any]) -> list[dict[str, Any]]:
    raw_words = segment.get("words")
    if not isinstance(raw_words, list) or not raw_words:
        return []
    out: list[dict[str, Any]] = []
    for w in raw_words:
        if not isinstance(w, dict):
            return []
        ws = w.get("start")
        we = w.get("end")
        if not isinstance(ws, (int, float)) or not isinstance(we, (int, float)):
            return []
        out.append({"start": float(ws), "end": float(we), "word": str(w.get("word") or "")})
    return out


def _build_word_runs(
    words: list[dict[str, Any]],
    turns: list[DiarizationTurn],
    start_cursor: int,
    *,
    fallback_tolerance_s: float,
    min_switch_words: int,
    min_switch_seconds: float,
) -> list[SpeakerWordRun]:
    """Group timestamped words into smoothed speaker runs, suppressing short jitter."""
    if not words:
        return []

    raw_items: list[tuple[str | None, float, float, str]] = []
    cursor = start_cursor
    for w in words:
        ws = w["start"]
        we = w["end"]
        text = w["word"]
        spk, _ratio, cursor = _attribute_span(
            ws, we, turns, cursor, fallback_tolerance_s=fallback_tolerance_s
        )
        raw_items.append((spk, ws, we, text))

    def _collapse(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        merged: list[dict[str, Any]] = []
        for it in items:
            if merged and merged[-1]["speaker"] == it["speaker"]:
                merged[-1]["end"] = max(merged[-1]["end"], it["end"])
                merged[-1]["words"] += it["words"]
                merged[-1]["text"] += it["text"]
            else:
                merged.append(
                    {
                        "speaker": it["speaker"],
                        "start": it["start"],
                        "end": it["end"],
                        "words": it["words"],
                        "text": it["text"],
                    }
                )
        return merged

    runs = _collapse(
        [
            {"speaker": spk, "start": ws, "end": we, "words": 1, "text": txt}
            for spk, ws, we, txt in raw_items
        ]
    )

    # Iteratively absorb runs shorter than the switch threshold into their neighbor.
    changed = True
    while changed and len(runs) > 1:
        changed = False
        for idx, run in enumerate(runs):
            dur = run["end"] - run["start"]
            if run["words"] < min_switch_words or dur < min_switch_seconds:
                if idx == 0:
                    target = 1
                elif idx == len(runs) - 1:
                    target = idx - 1
                else:
                    left_dur = runs[idx - 1]["end"] - runs[idx - 1]["start"]
                    right_dur = runs[idx + 1]["end"] - runs[idx + 1]["start"]
                    target = idx - 1 if left_dur >= right_dur else idx + 1
                runs[idx]["speaker"] = runs[target]["speaker"]
                runs = _collapse(runs)
                changed = True
                break

    out: list[SpeakerWordRun] = []
    for run in runs:
        cleaned = run["text"].strip()
        if cleaned:
            out.append(
                SpeakerWordRun(
                    speaker=run["speaker"],
                    start=run["start"],
                    end=run["end"],
                    text=cleaned,
                )
            )
    return out


def align_segments(
    segments: list[dict[str, Any]],
    result: DiarizationResult,
    *,
    speaker_order: str = "duration",
    use_exclusive: bool = True,
    fallback_tolerance_s: float = 1.0,
    min_switch_words: int = 2,
    min_switch_seconds: float = 0.5,
) -> tuple[list[AlignedSegment], list[SpeakerSummary]]:
    """Align diarization turns onto transcript segments and summarize speakers."""
    source_turns = (
        result.exclusive_turns
        if (use_exclusive and result.exclusive_turns)
        else result.turns
    )
    sorted_source = sorted(source_turns, key=lambda t: (t.start, t.end, t.speaker))
    speaker_map = build_speaker_map(sorted_source, order=speaker_order)
    mapped_turns = [
        DiarizationTurn(start=t.start, end=t.end, speaker=speaker_map[t.speaker])
        for t in sorted_source
    ]

    aligned: list[AlignedSegment] = []
    sample_by_speaker: dict[str, str] = {}
    cursor = 0

    for idx, seg in enumerate(segments or []):
        start = float(seg.get("start") or 0.0)
        end = float(seg.get("end") or start)
        text = str(seg.get("text") or "").strip()

        spk, ov_ratio, cursor = _attribute_span(
            start, end, mapped_turns, cursor, fallback_tolerance_s=fallback_tolerance_s
        )
        words = _valid_words(seg)
        word_runs = (
            _build_word_runs(
                words,
                mapped_turns,
                cursor,
                fallback_tolerance_s=fallback_tolerance_s,
                min_switch_words=min_switch_words,
                min_switch_seconds=min_switch_seconds,
            )
            if words
            else []
        )
        distinct_run_speakers = {r.speaker for r in word_runs}
        has_mid_cue_switch = len(word_runs) > 1 and len(distinct_run_speakers) > 1

        if spk is not None and spk not in sample_by_speaker and text:
            sample_by_speaker[spk] = text[:90]

        aligned.append(
            AlignedSegment(
                index=idx,
                start=start,
                end=end,
                text=text,
                speaker=spk,
                speaker_overlap_ratio=round(ov_ratio, 3),
                word_runs=word_runs,
                has_mid_cue_switch=has_mid_cue_switch,
            )
        )

    # Build per-speaker summaries ordered by S0, S1, ..., S10, ...
    reverse_map = {sid: raw for raw, sid in speaker_map.items()}
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    first_seen: dict[str, float] = {}
    last_seen: dict[str, float] = {}
    for t in mapped_turns:
        dur = max(0.0, t.end - t.start)
        totals[t.speaker] = totals.get(t.speaker, 0.0) + dur
        counts[t.speaker] = counts.get(t.speaker, 0) + 1
        if t.speaker not in first_seen or t.start < first_seen[t.speaker]:
            first_seen[t.speaker] = t.start
        if t.speaker not in last_seen or t.end > last_seen[t.speaker]:
            last_seen[t.speaker] = t.end

    total_speech = sum(totals.values())
    summaries: list[SpeakerSummary] = []
    ordered_ids = sorted(totals.keys(), key=lambda sid: int(sid[1:]))
    for sid in ordered_ids:
        dur = totals[sid]
        summaries.append(
            SpeakerSummary(
                speaker_id=sid,
                raw_label=reverse_map.get(sid, sid),
                total_seconds=round(dur, 2),
                share=(dur / total_speech) if total_speech > 0 else 0.0,
                turn_count=counts[sid],
                first_seen=round(first_seen[sid], 2),
                last_seen=round(last_seen[sid], 2),
                sample_text=sample_by_speaker.get(sid, ""),
            )
        )

    return aligned, summaries


def _collect_transitions(
    aligned_segments: list[AlignedSegment],
) -> list[tuple[float, str, str]]:
    """Collect (timestamp, prev_speaker, next_speaker) change events."""
    events: list[tuple[float, str, str]] = []
    prev_spk: str | None = None
    for seg in aligned_segments:
        if seg.has_mid_cue_switch and seg.word_runs:
            for run in seg.word_runs:
                if run.speaker is None:
                    continue
                if prev_spk is not None and run.speaker != prev_spk:
                    events.append((run.start, prev_spk, run.speaker))
                prev_spk = run.speaker
        else:
            if seg.speaker is None:
                continue
            if prev_spk is not None and seg.speaker != prev_spk:
                events.append((seg.start, prev_spk, seg.speaker))
            prev_spk = seg.speaker
    return events


def _nearest_transition(
    target_t: float,
    events: list[tuple[float, str, str]],
    tolerance_s: float,
) -> tuple[str | None, float | None]:
    best: tuple[float, str, str] | None = None
    best_abs = tolerance_s + 1e-9
    for ev in events:
        abs_delta = abs(ev[0] - target_t)
        if abs_delta <= tolerance_s and abs_delta < best_abs:
            best_abs = abs_delta
            best = ev
    if best is None:
        return None, None
    return f"{best[1]}->{best[2]}", round(best[0] - target_t, 2)


def analyze_ad_boundaries(
    aligned_segments: list[AlignedSegment],
    episode_meta: dict[str, Any],
    *,
    tolerance_s: float = 5.0,
) -> list[AdBoundaryCheck]:
    """Check whether speaker transitions occur within +-tolerance_s of existing adMarkers."""
    markers = episode_meta.get("adMarkers")
    if not isinstance(markers, list) or not markers:
        return []

    events = _collect_transitions(aligned_segments)
    checks: list[AdBoundaryCheck] = []
    for idx, marker in enumerate(markers):
        if not isinstance(marker, dict):
            continue
        raw_start = marker.get("start", marker.get("startTime"))
        raw_end = marker.get("end", marker.get("endTime"))
        if raw_start is None or raw_end is None:
            continue
        start = float(raw_start)
        end = float(raw_end)
        category = str(marker.get("category") or marker.get("type") or "ad")
        sponsor = marker.get("sponsor") or marker.get("sponsorName") or marker.get("sponsor_name")
        start_tr, start_delta = _nearest_transition(start, events, tolerance_s)
        end_tr, end_delta = _nearest_transition(end, events, tolerance_s)
        checks.append(
            AdBoundaryCheck(
                ad_index=idx,
                category=category,
                sponsor=str(sponsor) if sponsor else None,
                start=round(start, 2),
                end=round(end, 2),
                start_transition=start_tr,
                start_delta_s=start_delta,
                end_transition=end_tr,
                end_delta_s=end_delta,
            )
        )
    return checks
