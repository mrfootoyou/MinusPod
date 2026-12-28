"""Tests for speaker canonicalization, segment/word alignment, and ad-boundary checks."""

from __future__ import annotations

from diarizebench.align import align_segments, analyze_ad_boundaries, build_speaker_map
from diarizebench.sidecar_client import DiarizationResult, DiarizationTurn


def _make_result(turns: list[DiarizationTurn]) -> DiarizationResult:
    duration = max((t.end for t in turns), default=0.0)
    return DiarizationResult(
        backend="pyannote-community-1",
        model="pyannote/speaker-diarization-community-1",
        device="cuda",
        audio_duration_seconds=duration,
        speaker_count=len({t.speaker for t in turns}),
        exclusive_turns=turns,
        turns=turns,
    )


def test_twelve_speakers_duration_and_arrival_ordering() -> None:
    turns = []
    # 12 speakers: SPEAKER_00 appears first with shortest duration (1s),
    # SPEAKER_11 appears last with longest duration (12s).
    t = 0.0
    for i in range(12):
        dur = float(i + 1)
        turns.append(DiarizationTurn(start=t, end=t + dur, speaker=f"SPEAKER_{i:02d}"))
        t += dur

    dur_map = build_speaker_map(turns, order="duration")
    assert len(dur_map) == 12
    assert dur_map["SPEAKER_11"] == "S0"
    assert dur_map["SPEAKER_00"] == "S11"

    arr_map = build_speaker_map(turns, order="arrival")
    assert arr_map["SPEAKER_00"] == "S0"
    assert arr_map["SPEAKER_11"] == "S11"

    segments = [{"start": tr.start, "end": tr.end, "text": f"Turn {idx}"} for idx, tr in enumerate(turns)]
    aligned, summaries = align_segments(segments, _make_result(turns), speaker_order="duration")
    assert [s.speaker_id for s in summaries] == [f"S{i}" for i in range(12)]
    assert aligned[0].speaker == "S11"
    assert aligned[-1].speaker == "S0"


def test_overlap_attribution_nearest_fallback_and_uncovered() -> None:
    turns = [
        DiarizationTurn(start=0.0, end=10.0, speaker="A"),
        DiarizationTurn(start=10.0, end=15.0, speaker="B"),
        DiarizationTurn(start=30.0, end=40.0, speaker="A"),
    ]
    segments = [
        {"start": 8.0, "end": 11.0, "text": "Mostly A"},
        {"start": 15.6, "end": 16.0, "text": "Within 1s fallback to B"},
        {"start": 20.0, "end": 22.0, "text": "Far from any turn"},
    ]
    aligned, _ = align_segments(segments, _make_result(turns), speaker_order="duration")
    assert aligned[0].speaker == "S0"
    assert aligned[0].speaker_overlap_ratio == round(2.0 / 3.0, 3)
    assert aligned[1].speaker == "S1"
    assert aligned[1].speaker_overlap_ratio == 0.0
    assert aligned[2].speaker is None


def test_word_level_mid_cue_switch_and_jitter_suppression() -> None:
    turns = [
        DiarizationTurn(start=0.0, end=5.0, speaker="HOST"),
        DiarizationTurn(start=5.0, end=10.0, speaker="AD"),
    ]
    # Real mid-cue switch: >=2 words and >=0.5s on each side.
    seg_switch = {
        "start": 3.0,
        "end": 7.0,
        "text": "Back soon. Sponsored by Acme Coffee.",
        "words": [
            {"start": 3.0, "end": 3.9, "word": "Back "},
            {"start": 3.9, "end": 4.9, "word": "soon. "},
            {"start": 5.0, "end": 5.6, "word": "Sponsored "},
            {"start": 5.6, "end": 6.1, "word": "by "},
            {"start": 6.1, "end": 6.6, "word": "Acme "},
            {"start": 6.6, "end": 7.0, "word": "Coffee."},
        ],
    }
    # Jitter switch: single brief word bleeding across turn edge should be suppressed.
    seg_jitter = {
        "start": 4.7,
        "end": 7.0,
        "text": "Yes sponsored by Acme now.",
        "words": [
            {"start": 4.7, "end": 4.95, "word": "Yes "},
            {"start": 5.0, "end": 5.6, "word": "sponsored "},
            {"start": 5.6, "end": 6.1, "word": "by "},
            {"start": 6.1, "end": 6.6, "word": "Acme "},
            {"start": 6.6, "end": 7.0, "word": "now."},
        ],
    }
    aligned, _ = align_segments([seg_switch, seg_jitter], _make_result(turns), speaker_order="arrival")
    assert aligned[0].has_mid_cue_switch is True
    assert [(r.speaker, r.text) for r in aligned[0].word_runs] == [
        ("S0", "Back soon."),
        ("S1", "Sponsored by Acme Coffee."),
    ]
    assert aligned[1].has_mid_cue_switch is False
    assert len(aligned[1].word_runs) == 1
    assert aligned[1].word_runs[0].speaker == "S1"


def test_ad_boundary_checks_within_and_outside_tolerance() -> None:
    turns = [
        DiarizationTurn(start=0.0, end=60.0, speaker="HOST"),
        DiarizationTurn(start=61.0, end=91.0, speaker="VOICE_ACTOR"),
        DiarizationTurn(start=92.0, end=200.0, speaker="HOST"),
    ]
    segments = [
        {"start": 0.0, "end": 60.0, "text": "Show part 1"},
        {"start": 61.0, "end": 91.0, "text": "Buy Acme"},
        {"start": 92.0, "end": 200.0, "text": "Show part 2"},
    ]
    aligned, _ = align_segments(segments, _make_result(turns), speaker_order="duration")
    meta = {
        "adMarkers": [
            {"start": 60.0, "end": 90.0, "category": "sponsor", "sponsor": "Acme"},
            {"start": 130.0, "end": 160.0, "category": "self_promo"},
        ]
    }
    checks = analyze_ad_boundaries(aligned, meta, tolerance_s=5.0)
    assert len(checks) == 2
    assert checks[0].start_transition == "S0->S1"
    assert checks[0].start_delta_s == 1.0
    assert checks[0].end_transition == "S1->S0"
    assert checks[0].end_delta_s == 2.0
    assert checks[1].start_transition is None
    assert checks[1].end_transition is None
