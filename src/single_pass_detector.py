"""Single-pass strict-schema ad detector ("MinusPod Lite" mode).

Sends the entire episode transcript in one LLM call using integer cue IDs,
enforces a strict JSON Schema via ``response_format``, supplies feed historical
patterns plus transcript-matched global sponsors, and resolves cuts with only
minimal deterministic post-processing (no sliding windows, heuristic boundary
sweeps, reviewer pass, or pass-2 verification).
"""
from __future__ import annotations

import json
import logging
import re
from typing import Literal

from ad_detector.boundaries import effective_resolved_action
from ad_detector.prompts import AD_SCHEMA_TEXT_MAX_CHARS, log_assembled_system_prompt
from config import (
    CORRECTION_MATCH_MIN_COVERAGE,
    DEFAULT_SEGMENT_ACTION,
    DESCRIPTION_CHAPTER_STAGE,
    DIARIZATION_MAX_SUMMARY_SPEAKERS,
    DIARIZATION_REANCHOR_INTERVAL,
    ModelNotConfiguredError,
    SEGMENT_CATEGORIES,
    is_keep_like,
    repair_segment_category,
    resolve_single_pass_diarization_enabled,
)
import run_context
import speaker_diarizer
from llm_capabilities import PASS_AD_DETECTION_1
from llm_client import (
    ProviderRateLimitedError,
    get_effective_provider,
    is_connectivity_error,
    is_limit_exceeded_error,
    is_not_found_error,
    is_permanent_request_rejection_status,
    is_rate_limit_error,
    is_retryable_error,
)
from llm_route import live_route_params
from config import resolve_stage_tunables
from sponsor_normalize import segment_category_for
from sponsor_service import prompt_sponsor_name
from utils.constants import SPONSOR_MAX_NAME_CHARS
from utils.http import redact_log_text
from utils.llm_call import call_llm_for_window
from utils.markers import (
    covering_confirm,
    finite_number,
    is_auto_closed,
    overlap_ratio,
    recut_hold_stands,
    stored_hold_reason,
)
from utils.prompt import (
    finalize_prompt,
    format_prompt_code_block,
    render_prompt,
    scrub_description,
    strip_comments_from_prompt,
    truncate_text,
)

logger = logging.getLogger('podcast.claude')

SINGLE_PASS_STAGE = 'single_pass'
MIN_SINGLE_PASS_DURATION_SECONDS = 5.0
MAX_FEED_PATTERN_HINTS = 20
MAX_GLOBAL_SPONSOR_HINTS = 25
PATTERN_SNIPPET_CHARS = 120
_PODCAST_DESC_MAX_CHARS = 500
_EPISODE_DESC_MAX_CHARS = 1200
_IGNORED_CATEGORIES = ('main_content', 'transition', 'teaser')

_TOKEN_RE = re.compile(r'[^\W_]+')

SINGLE_PASS_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start": {
                        "type": "integer",
                        "description": "Exact zero-based integer [id] of the first cue containing the segment.",
                    },
                    "end": {
                        "type": "integer",
                        "description": "Exact zero-based integer [id] of the last cue containing the segment (inclusive).",
                    },
                    "start_text": {
                        "type": ["string", "null"],
                        "maxLength": AD_SCHEMA_TEXT_MAX_CHARS,
                        "description": "3 to 6 consecutive verbatim words opening the segment ONLY if it starts mid-cue; otherwise null.",
                    },
                    "end_text": {
                        "type": ["string", "null"],
                        "maxLength": AD_SCHEMA_TEXT_MAX_CHARS,
                        "description": "3 to 6 consecutive verbatim words closing the segment ONLY if it ends mid-cue; otherwise null.",
                    },
                    "sponsor_name": {
                        "type": ["string", "null"],
                        "maxLength": SPONSOR_MAX_NAME_CHARS,
                        "description": "Canonical brand, product, or promoted show/offer name for promotional segments; null otherwise.",
                    },
                    "reason": {
                        "type": ["string", "null"],
                        "maxLength": AD_SCHEMA_TEXT_MAX_CHARS,
                        "description": "Brief one-sentence classification rationale.",
                    },
                    "category": {
                        "type": "string",
                        "enum": list(SEGMENT_CATEGORIES),
                        "description": "Segment classification category.",
                    },
                    "confidence": {
                        "type": "number",
                        "description": "Lowest-certainty score from 0.0 to 1.0 across category, boundaries, and sponsor.",
                    },
                },
                "required": [
                    "start",
                    "end",
                    "start_text",
                    "end_text",
                    "sponsor_name",
                    "reason",
                    "category",
                    "confidence",
                ],
                "additionalProperties": False,
            },
        },
    },
    "required": ["segments"],
    "additionalProperties": False,
}

SINGLE_PASS_SYSTEM_PROMPT = """
You are a precision podcast transcript segmentation engine. Identify all non-main content segments in an indexed podcast transcript and return them matching the required JSON schema.

## Input Format
- **Episode Metadata**: Show/episode context, optional show notes, detected speaker summary (when diarization ran), historical feed ad patterns, and known sponsors mentioned in this transcript. Use metadata to recognize recurring reads and normalize brand spellings, but always verify against the transcript itself.
- **Transcript**: Zero-based cues formatted as `[id] text` or `[id, speaker] text` (e.g. `[41, S3]`). When speaker IDs (`S0`, `S1`, ...) are present, they appear on speaker changes, after gaps, and periodically during long turns; unlabeled cues continue the previous speaker. `[gap X.Xs]` markers indicate non-transcribed pauses (silence, music, or jingles) and gaps >= 1.5s frequently align with dynamic ad insertions and mid-roll transitions.
- **Speaker IDs (supporting evidence only)**: Speaker IDs come from automated audio clustering ordered by total speaking time (`S0` is the most frequent voice), with a speaker breakdown in Episode Metadata. Treat speaker IDs as **supporting evidence only** alongside transcript content and gaps—never as a hard rule. Host-read ads commonly share a host's speaker ID (`S0`), and clustering can occasionally split one speaker across music/mic changes or merge similar voices; always base final classifications and boundaries on what is actually said.

## Categories (Return Only These 7)
- `sponsor`: Sustained promotion for an outside commercial brand, product, service, or PSA (host-read or dynamically inserted).
- `cross_promo`: Sustained promotion or trailer for another podcast, channel, event, or network bundle.
- `self_promo`: Sustained promotion for the current show, host, memberships, Patreon, merch, live dates, newsletter, or show channels.
- `interaction`: Direct calls to action asking listeners to rate, review, subscribe, comment, or submit questions/stories. Addressing listeners or airing/answering past submissions remains main content.
- `intro`: Non-substantive opening material (theme music, show ID, boilerplate host intro, opening previews). May follow a cold open; ends when substantive discussion or guest introduction begins.
- `outro`: Explicit episode wrap-up after substantive discussion (sign-off, credits, closing theme, network tagline). Post-credit discussions remain main content.
- `recap`: Summary of prior episodes ("previously on"). Current-episode summaries remain main content.

## Retention Rule (Do Not Return)
Omit all substantive `main_content` (stories, reporting, interviews, Q&A, aired listener responses/voicemails, cold opens, current-episode summaries, guest introductions/bios, brief transitions, mid-episode teasers, neutral brand mentions, editorial product discussion, and brief guest plugs). When in doubt, retain as main content.

## Boundary Rules
1. **Inclusive cue spans**: Set `start` and `end` to the exact integer `id` from `[id]` or `[id, speaker]` for the first and last cue containing the segment. Never invent IDs.
2. **Independent mid-cue quotes**: Set `start_text` to 3–6 consecutive verbatim words at the segment's opening **only** if it starts mid-cue; otherwise `null`. Set `end_text` to 3–6 consecutive verbatim words at the segment's closing **only** if it ends mid-cue; otherwise `null`.
3. **Separate contiguous sponsors**: Emit a separate segment for each distinct sponsor even when read back-to-back in one ad break. Merge adjacent same-category non-promotional segments separated by < 5s.
4. **Mid-cue splits**: If one cue contains the boundary between two returned segments, include that cue ID in both spans and use `start_text`/`end_text` to pinpoint the split.
5. **Conservative host-read boundaries**: Include scripted sponsor disclosures, hooks, disclaimers, and CTAs; do not clip organic host conversation preceding the ad pivot or the first sentence returning to the main topic.
6. **Confidence calibration**: Score the lowest-certainty aspect (category, boundary, or sponsor): `0.9+` clear/unambiguous, `0.7–0.8` likely but slightly ambiguous, `<=0.6` plausible alternative interpretation.

<!--
No output format/schema - This prompt is intended for providers which support
structured output who also share the schema with the model. Users may use the
system override prompt to inject the schema.
{output_format}
-->

{examples}
""".strip()

SINGLE_PASS_SYSTEM_PROMPT_EXAMPLES = """
## Example (Mid-Cue Start, Clean Cue End)
Input:
```transcript-with-indexes
[41, S0] We'll get back to the interview in a moment. This episode is sponsored by Acme Coffee.
[42] Visit acme.example today to get 20% off your first order.
[gap 2.1s]
[43, S0] Welcome back to our conversation with Dr. Patel.
```
Output:
```json
{"segments":[{"start":41,"end":42,"start_text":"This episode is sponsored by Acme","end_text":null,"sponsor_name":"Acme Coffee","reason":"Paid mid-roll ad read for Acme Coffee with promo CTA.","category":"sponsor","confidence":0.95}]}
```

If no non-main segments exist, return `{"segments": []}`.
""".strip()


def _format_heading(heading: str, level: int, content: str = "") -> str:
    body = content.strip()
    prefix = f"{'#' * min(max(1, level), 6)} {heading.strip()}\n"
    return f"{prefix}{body}\n" if body else prefix


def _format_section(title: str, content: str = "", one_line: bool = False) -> str:
    body = content.strip()
    if not body:
        return f"**{title.strip()}:**\n"
    sep = " " if one_line else "\n"
    return f"**{title.strip()}:**{sep}{body}\n"


def _format_list(lines: list[str]) -> str:
    cleaned = [f"- {line.strip()}" for line in lines if line and line.strip()]
    return "\n".join(cleaned) + "\n" if cleaned else ""


def _apply_system_prompt_override(prompt: str, db=None) -> str:
    override = ''
    if db is not None:
        try:
            override = db.get_setting('system_prompt_override')
            override = override.strip() if override else ''
        except Exception as exc:
            logger.warning(f"Could not load system_prompt_override: {exc}")
    if override:
        override = _format_heading("Additional Instructions (these take precedence)",
                                   level=2,
                                   content=strip_comments_from_prompt(override))
    if override and '{override}' not in prompt:
        # append the override if the prompt doesn't contain the placeholder
        prompt += '\n\n' + override
    else:
        prompt = render_prompt(prompt, override=override)
    return prompt


def get_single_pass_system_prompt(db=None) -> str:
    """Return the single-pass system prompt with optional global system_prompt_override applied."""
    prompt = strip_comments_from_prompt(SINGLE_PASS_SYSTEM_PROMPT)
    # apply the override first
    prompt = _apply_system_prompt_override(prompt, db)
    # now compose the final prompt
    output_format = _format_heading(
        "Output Schema", level=2,
        content=format_prompt_code_block(
            json.dumps(SINGLE_PASS_JSON_SCHEMA, indent=2),
            language='json+schema')
        ) if '{output_format}' in prompt else ''
    return finalize_prompt(
        render_prompt(
            prompt,
            output_format=output_format,
            examples=strip_comments_from_prompt(SINGLE_PASS_SYSTEM_PROMPT_EXAMPLES),
        ))


def format_indexed_transcript(
    segments: list[dict],
    min_gap_callout: float = 1.5,
    segment_speakers: list[str | None] | None = None,
    reanchor_interval: int = DIARIZATION_REANCHOR_INTERVAL,
) -> list[str]:
    """Render transcript cues as ``[idx] text`` or ``[idx, Sx] text`` with gap callouts.

    When ``segment_speakers`` aligns with ``segments``, speaker IDs are emitted
    on speaker changes, immediately after ``[gap ...]`` markers, and every
    ``reanchor_interval`` cues during long uninterrupted turns.
    """
    use_speakers = (
        segment_speakers is not None and len(segment_speakers) == len(segments or [])
    )
    lines: list[str] = []
    prev_end: float | None = None
    prev_speaker: str | None = None
    has_emitted_speaker = False
    cues_since_tag = 0
    gap_displayed = False
    for idx, seg in enumerate(segments or []):
        start = float(seg.get('start') or 0.0)
        end = float(seg.get('end') or start)
        gap_just_emitted = False
        if prev_end is not None:
            gap = max(0.0, start - prev_end)
            if gap >= min_gap_callout:
                lines.append(
                    f"[gap of {gap:.1f}s (no transcript, likely silence, jingle, or unintelligible speech)]"
                    if not gap_displayed
                    else f"[gap {gap:.1f}s]"
                )
                gap_displayed = True
                gap_just_emitted = True
        text = (seg.get('text') or '').strip()
        if use_speakers:
            spk = segment_speakers[idx]
            if spk is None:
                lines.append(f"[{idx}] {text}")
                prev_speaker = None
                has_emitted_speaker = False
                cues_since_tag = 0
            else:
                emit_tag = (
                    not has_emitted_speaker
                    or spk != prev_speaker
                    or gap_just_emitted
                    or (reanchor_interval > 0 and cues_since_tag >= reanchor_interval)
                )
                if emit_tag:
                    lines.append(f"[{idx}, {spk}] {text}")
                    cues_since_tag = 0
                else:
                    lines.append(f"[{idx}] {text}")
                    cues_since_tag += 1
                prev_speaker = spk
                has_emitted_speaker = True
        else:
            lines.append(f"[{idx}] {text}")
        prev_end = end
    return lines


def _fmt_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_speaker_summary(
    speakers,
    max_speakers: int = DIARIZATION_MAX_SUMMARY_SPEAKERS,
) -> str:
    """Format a compact speaker share breakdown for Episode Metadata."""
    if not speakers:
        return ""
    items: list[str] = []
    for spk in speakers[:max_speakers]:
        items.append(
            f"{spk.speaker_id}: {_fmt_mmss(spk.total_seconds)} "
            f"({spk.share * 100:.1f}%, {spk.turn_count} turns)"
        )
    extra = len(speakers) - max_speakers
    if extra > 0:
        items.append(f"... plus {extra} minor speaker/clip cluster(s)")
    return _format_section("Detected Speakers (supporting evidence only)", _format_list(items))


def _resolve_sponsor_name(pattern: dict) -> str | None:
    sponsor = pattern.get('sponsor')
    if not sponsor:
        return None
    resolved = prompt_sponsor_name(sponsor, pattern.get('sponsor_origin'))
    if not resolved:
        return None
    cleaned = resolved.strip()
    if cleaned.lower() in ('unknown', 'advertisement detected', ''):
        return None
    return cleaned


def _parse_string_list(raw) -> list[str]:
    """Normalize a JSON array string, list/tuple, or plain string into non-empty strings."""
    if not raw:
        return []
    items = raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return []
        if stripped.startswith('['):
            try:
                items = json.loads(stripped)
            except (ValueError, TypeError):
                return [stripped]
        else:
            return [stripped]
    if isinstance(items, (list, tuple)):
        return [item.strip() for item in items if isinstance(item, str) and item.strip()]
    return []


def _extract_pattern_snippet(pattern: dict) -> str:
    """Extract a representative snippet from an ad_patterns row."""
    val = pattern.get('text_template')
    if isinstance(val, str) and val.strip():
        return val.strip()
    for field in ('intro_variants', 'outro_variants'):
        items = _parse_string_list(pattern.get(field))
        if items:
            return items[0]
    for field in ('intro_text', 'outro_text'):
        val = pattern.get(field)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ''


def _format_ctas(raw) -> str:
    """Format known_sponsors.common_ctas (JSON list string, list[str], or plain string)."""
    return ', '.join(_parse_string_list(raw))


def build_historical_ads_context(
    slug: str,
    segments: list[dict],
    db,
    sponsor_service,
) -> str:
    """Build feed pattern hints plus transcript-matched global sponsors."""
    feed_bullets: list[str] = []
    covered_keys: set[str] = set()

    if db and slug:
        try:
            # ad_patterns.podcast_id stores the feed slug, not integer podcasts.id.
            patterns = db.get_ad_patterns(podcast_id=slug, for_matching=True) or []
            sponsor_categories = db.get_sponsor_segment_categories() or {}
        except Exception as exc:
            logger.warning(f"Could not fetch feed patterns for {slug}: {exc}")
            patterns, sponsor_categories = [], {}

        sorted_patterns = sorted(
            patterns,
            key=lambda p: (
                int(p.get('confirmation_count') or 0),
                str(p.get('last_matched_at') or ''),
            ),
            reverse=True,
        )

        seen_entries: set[tuple[str, str]] = set()
        for p in sorted_patterns:
            if len(feed_bullets) >= MAX_FEED_PATTERN_HINTS:
                break
            sponsor = _resolve_sponsor_name(p)
            key = sponsor.lower() if sponsor else ''
            category = (
                (sponsor_categories.get(key) if key else None)
                or p.get('sponsor_segment_category')
                or p.get('category')
                or 'sponsor'
            )
            snippet_raw = _extract_pattern_snippet(p)
            snippet = truncate_text(snippet_raw, PATTERN_SNIPPET_CHARS)
            dedupe_key = (key, snippet.lower())
            if dedupe_key in seen_entries:
                continue
            seen_entries.add(dedupe_key)
            label = f"{sponsor} ({category})" if sponsor else f"Recurring {category}"
            line = f"{label}: \"{snippet}\"" if snippet else f"{label}."
            feed_bullets.append(line)
            if key:
                covered_keys.add(key)

    global_bullets: list[str] = []
    if sponsor_service and segments:
        try:
            full_text = ' '.join((s.get('text') or '').strip() for s in segments)
            offsets = sponsor_service.brand_mention_offsets(full_text) or {}
            rows_by_key: dict[str, dict] = {}
            for row in sponsor_service.brand_rows() or []:
                name = (row.get('name') or '').strip()
                if name:
                    rows_by_key[name.lower()] = row

            ranked = sorted(
                offsets.items(),
                key=lambda item: (-len(item[1]), item[1][0]),
            )
            for brand_name, _locs in ranked:
                if len(global_bullets) >= MAX_GLOBAL_SPONSOR_HINTS:
                    break
                key = brand_name.strip().lower()
                if not key or key in covered_keys:
                    continue
                row = rows_by_key.get(key) or {}
                resolved_name = prompt_sponsor_name(brand_name, row.get('origin'))
                if not resolved_name:
                    continue
                cat = row.get('segment_category') or 'sponsor'
                ctas = _format_ctas(row.get('common_ctas'))
                entry = f"{resolved_name} ({cat})"
                if ctas:
                    entry += f" — CTAs: {truncate_text(ctas, 80)}"
                global_bullets.append(entry)
                covered_keys.add(key)
        except Exception as exc:
            logger.warning(f"Could not match global sponsors for {slug}: {exc}")

    sections: list[str] = []
    if feed_bullets:
        sections.append(
            _format_section(
                "Historical Ad Patterns",
                _format_list(feed_bullets),
            )
        )
    if global_bullets:
        sections.append(
            _format_section(
                "Sponsor Watchlist (non-exhaustive)",
                _format_list(global_bullets),
            )
        )
    return "\n".join(sections)


def build_user_prompt(
    ctx,
    segments: list[dict],
    historical_context: str = "",
    diarization=None,
) -> str:
    """Build the single-pass user prompt with episode metadata, priors, and indexed transcript."""
    podcast_name = re.sub(r'(?:\r?\n)+', ', ', (getattr(ctx, 'podcast_name', None) or 'Unknown'))
    episode_title = re.sub(r'(?:\r?\n)+', ', ', (getattr(ctx, 'episode_title', None) or 'Unknown'))
    podcast_desc = scrub_description(getattr(ctx, 'podcast_description', None), _PODCAST_DESC_MAX_CHARS, split_location=0.60)
    episode_desc = scrub_description(getattr(ctx, 'episode_description', None), _EPISODE_DESC_MAX_CHARS, split_location=0.60)
    detection_notes = (getattr(ctx, 'detection_notes', None) or '').strip()
    speaker_summary = format_speaker_summary(diarization.speakers) if diarization else ""
    transcript_lines = format_indexed_transcript(
        segments,
        segment_speakers=diarization.segment_speakers if diarization else None,
    )

    meta_parts: list[str] = []
    meta_parts.append(_format_section("Podcast Name", podcast_name, one_line=True))
    meta_parts.append(_format_section("Podcast Description", podcast_desc)) if podcast_desc else None
    meta_parts.append(_format_section("Episode Title", episode_title, one_line=True))
    meta_parts.append(_format_section("Episode Description", episode_desc)) if episode_desc else None
    meta_parts.append(_format_section("Show Notes", detection_notes)) if detection_notes else None
    meta_parts.append(speaker_summary) if speaker_summary else None
    meta_parts.append(historical_context) if historical_context else None

    return finalize_prompt(
        f"{_format_heading("Episode Metadata", 2, "\n".join(meta_parts))}"
        "\n"
        f"{_format_heading("Transcript", 2, format_prompt_code_block("\n".join(transcript_lines),
                                                                     language='transcript-with-indexes'))}"
    )


def _quote_tokens(text: str | None) -> list[str]:
    return _TOKEN_RE.findall(str(text or '').casefold())


def _extract_segment_words(segment: dict) -> list[dict] | None:
    words = segment.get('words')
    if not isinstance(words, list) or not words:
        return None
    valid: list[dict] = []
    for w in words:
        if not isinstance(w, dict) or not isinstance(w.get('word'), str):
            return None
        s, e = finite_number(w.get('start')), finite_number(w.get('end'))
        if s is None or e is None or e < s:
            return None
        valid.append({'word': w['word'], 'start': s, 'end': e})
    return valid


def _find_unique_quote_edge(
    quote_tokens: list[str], words: list[dict], edge: Literal['start', 'end']
) -> float | None:
    tokens: list[tuple[str, int, int, int]] = []
    for word_idx, w in enumerate(words):
        parts = _quote_tokens(w['word'])
        for part_idx, part in enumerate(parts):
            tokens.append((part, word_idx, part_idx, len(parts)))

    qlen = len(quote_tokens)
    if len(tokens) < qlen:
        return None

    hits: list[tuple[int, int]] = []
    for i in range(len(tokens) - qlen + 1):
        group = tokens[i:i + qlen]
        if (
            group[0][2] == 0
            and group[-1][2] == group[-1][3] - 1
            and [t[0] for t in group] == quote_tokens
        ):
            hits.append((group[0][1], group[-1][1]))
    if len(hits) != 1:
        return None
    first_word, last_word = hits[0]
    return words[first_word]['start'] if edge == 'start' else words[last_word]['end']


def _align_mid_cue_edge(
    quote: str | None,
    seg_idx: int,
    segments: list[dict],
    edge: Literal['start', 'end'],
) -> float | None:
    """Align a single mid-cue quote to word-level timestamps independently of the opposite edge."""
    if not isinstance(quote, str) or not quote.strip():
        return None
    quote_tokens = _quote_tokens(quote)
    if len(quote_tokens) < 2:
        return None

    # Prefer the exact cue first; fall back to immediate neighbor if the cue shifted by 1.
    neighbor = seg_idx - 1 if edge == 'start' else seg_idx + 1
    candidates = [seg_idx]
    if 0 <= neighbor < len(segments):
        candidates.append(neighbor)

    for idx in candidates:
        words = _extract_segment_words(segments[idx])
        if not words:
            continue
        matched = _find_unique_quote_edge(quote_tokens, words, edge)
        if matched is not None:
            return matched
    return None


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _clamp_confidence(value) -> float:
    num = finite_number(value)
    if num is None:
        return 0.9
    return max(0.0, min(1.0, float(num)))


def parse_and_resolve_segments(
    response_text: str,
    segments: list[dict],
    *,
    slug: str = '',
    episode_id: str = '',
    db=None,
    ad_detector=None,
) -> list[dict]:
    """Strictly parse JSON schema output and resolve integer cue IDs to audio timestamps."""
    data = json.loads(response_text)
    if not isinstance(data, dict) or not isinstance(data.get('segments'), list):
        raise ValueError("Strict schema violation: response must be an object with a 'segments' list")

    n_segs = len(segments)
    resolved: list[dict] = []
    for item in data['segments']:
        if not isinstance(item, dict):
            raise ValueError("Strict schema violation: segment entry must be an object")

        start_idx: int = item.get('start')  # type:ignore
        end_idx: int = item.get('end')  # type:ignore
        if not _is_strict_int(start_idx) or not _is_strict_int(end_idx):
            logger.warning(
                f"[{slug}:{episode_id}] Dropping single-pass segment with non-integer indices: "
                f"start={start_idx!r}, end={end_idx!r}"
            )
            continue
        if start_idx < 0 or end_idx < start_idx or end_idx >= n_segs:
            logger.warning(
                f"[{slug}:{episode_id}] Dropping single-pass segment with out-of-range indices: "
                f"{start_idx}-{end_idx} (n={n_segs})"
            )
            continue

        raw_category = item.get('category')
        if raw_category in _IGNORED_CATEGORIES:
            continue
        category = repair_segment_category(raw_category)
        if category is None:
            logger.warning(
                f"[{slug}:{episode_id}] Dropping single-pass segment with unknown category: {raw_category!r}"
            )
            continue

        start_sec = float(segments[start_idx]['start'])
        end_sec = float(segments[end_idx]['end'])

        start_text = item.get('start_text')
        end_text = item.get('end_text')
        start_text_clean = start_text.strip() if isinstance(start_text, str) and start_text.strip() else None
        end_text_clean = end_text.strip() if isinstance(end_text, str) and end_text.strip() else None

        lo_bound = float(segments[max(0, start_idx - 1)]['start'])
        hi_bound = float(segments[min(n_segs - 1, end_idx + 1)]['end'])

        aligned_start = _align_mid_cue_edge(start_text_clean, start_idx, segments, 'start')
        aligned_end = _align_mid_cue_edge(end_text_clean, end_idx, segments, 'end')
        cand_start = aligned_start if aligned_start is not None and lo_bound <= aligned_start <= hi_bound else start_sec
        cand_end = aligned_end if aligned_end is not None and lo_bound <= aligned_end <= hi_bound else end_sec
        if cand_end > cand_start:
            start_sec, end_sec = cand_start, cand_end

        if end_sec - start_sec < MIN_SINGLE_PASS_DURATION_SECONDS:
            continue

        sponsor_raw = item.get('sponsor_name')
        sponsor = sponsor_raw.strip() if isinstance(sponsor_raw, str) and sponsor_raw.strip() else None
        reason_raw = item.get('reason')
        reason = reason_raw.strip() if isinstance(reason_raw, str) and reason_raw.strip() else None

        marker = {
            'start': start_sec,
            'end': end_sec,
            'duration': round(end_sec - start_sec, 2),
            'category': category,
            'sponsor': sponsor,
            'confidence': _clamp_confidence(item.get('confidence')),
            'reason': reason,
            'start_text': start_text_clean,
            'end_text': end_text_clean,
            'detection_stage': SINGLE_PASS_STAGE,
            'pass': 1,
            'source': SINGLE_PASS_STAGE,
            'validation_decision': 'cut',
        }
        if aligned_start is not None and start_sec == aligned_start:
            marker['quote_aligned_start'] = True
        if aligned_end is not None and end_sec == aligned_end:
            marker['quote_aligned_end'] = True
        resolved.append(marker)

    if resolved:
        if ad_detector is not None and hasattr(ad_detector, '_apply_sponsor_segment_categories'):
            resolved = ad_detector._apply_sponsor_segment_categories(resolved, slug, episode_id)
        elif db is not None:
            try:
                overrides = db.get_sponsor_segment_categories()
                for ad in resolved:
                    cat = segment_category_for(ad.get('sponsor'), overrides)
                    if cat:
                        ad['category'] = cat
            except Exception as exc:
                logger.warning(f"[{slug}:{episode_id}] Could not load sponsor categories: {exc}")

    resolved.sort(key=lambda ad: (ad['start'], ad['end']))
    return resolved


def _cut_action(action: str | None) -> str:
    return action if action in ('remove', 'beep') else DEFAULT_SEGMENT_ACTION


def _valid_spans(spans: list[dict] | None) -> list[tuple[float, float]]:
    return [
        (float(s['start']), float(s['end']))
        for s in (spans or ())
        if finite_number(s.get('start')) is not None
        and finite_number(s.get('end')) is not None
        and float(s['end']) > float(s['start'])
    ]


def _overlaps_fp(start: float, end: float, fp_spans: list[tuple[float, float]]) -> bool:
    return any(
        overlap_ratio(fs, fe, start, end) >= CORRECTION_MATCH_MIN_COVERAGE
        for fs, fe in fp_spans
    )


def _clamp_bounds(start: float, end: float, episode_duration: float) -> tuple[float, float] | None:
    lo = max(0.0, float(start))
    hi = min(float(end), float(episode_duration)) if episode_duration and episode_duration > 0 else float(end)
    return (lo, hi) if hi > lo else None


def _apply_confirmed_span(ad: dict, confirmed: dict, episode_duration: float) -> tuple[bool, dict | None]:
    span = confirmed.get('confirmed_span')
    if not isinstance(span, dict):
        return True, None
    c_start = finite_number(span.get('start'))
    c_end = finite_number(span.get('end'))
    if c_start is None or c_end is None:
        return True, None
    clamped = _clamp_bounds(c_start, c_end, episode_duration)
    if clamped is None or ad['start'] >= clamped[1] or ad['end'] <= clamped[0]:
        return False, None
    ad['start'] = max(ad['start'], clamped[0])
    ad['end'] = min(ad['end'], clamped[1])
    ad['duration'] = round(ad['end'] - ad['start'], 2)
    return True, dict(span)


def _mark_recut_accepted(ad: dict, action: str, validation: dict | None = None) -> None:
    for key in ('held_for_review', 'hold_reason', 'closed_hold_reason', 'rejection_reason'):
        ad.pop(key, None)
    ad['action_applied'] = _cut_action(action)
    ad['validation_decision'] = 'accept'
    if validation is not None:
        ad['validation'] = validation
    elif isinstance(ad.get('validation'), dict):
        ad['validation'] = {**ad['validation'], 'decision': 'ACCEPT'}


def _mark_recut_rejected(ad: dict) -> None:
    ad['was_cut'] = False
    for key in ('held_for_review', 'hold_reason', 'closed_hold_reason'):
        ad.pop(key, None)
    ad['validation_decision'] = 'rejected'
    ad['rejection_reason'] = 'user_false_positive'
    ad['validation'] = {
        'decision': 'REJECT',
        'adjusted_confidence': 0.0,
        'original_confidence': ad.get('confidence', 1.0),
        'flags': ['INFO: User marked as false positive'],
        'corrections': [],
    }


def _mark_recut_review(ad: dict, hold_reason: str | None) -> None:
    ad['was_cut'] = False
    ad['validation_decision'] = 'review'
    if hold_reason:
        ad['held_for_review'] = True
        ad['hold_reason'] = hold_reason
    else:
        ad.pop('held_for_review', None)
        ad.pop('hold_reason', None)
    prev_val = ad.get('validation') if isinstance(ad.get('validation'), dict) else {}
    ad['validation'] = {**prev_val, 'decision': 'REVIEW'}


def _classify_recut_ad(
    ad: dict,
    action: str,
    *,
    episode_duration: float,
    fp_spans: list[tuple[float, float]],
    confirmed_corrections: list[dict] | None,
    min_cut_confidence: float,
    hold_for_review: bool,
) -> bool:
    """Mutate ``ad`` with its recut decision; return True when it should be cut."""
    if ad.get('detection_stage') == DESCRIPTION_CHAPTER_STAGE:
        _mark_recut_accepted(ad, action, {'decision': 'ACCEPT', 'adjusted_confidence': 1.0, 'flags': []})
        return True

    if _overlaps_fp(ad['start'], ad['end'], fp_spans):
        _mark_recut_rejected(ad)
        return False

    confirmed = covering_confirm(ad['start'], ad['end'], confirmed_corrections)
    if confirmed is not None:
        applicable, confirmed_span = _apply_confirmed_span(ad, confirmed, episode_duration)
        if applicable:
            validation = {
                'decision': 'ACCEPT',
                'user_confirmed': True,
                'adjusted_confidence': 1.0,
                'original_confidence': ad.get('confidence'),
                'flags': ['INFO: User confirmed as ad'],
                'corrections': [],
            }
            if confirmed_span is not None:
                validation['confirmed_span'] = confirmed_span
            _mark_recut_accepted(ad, action, validation)
            return True

    if recut_hold_stands(ad, confirmed_corrections) or is_auto_closed(ad):
        _mark_recut_review(ad, stored_hold_reason(ad) or 'low_confidence')
        return False

    if ad.get('was_cut') or ad.get('detection_stage') == 'manual' or ad.get('source') == 'manual':
        _mark_recut_accepted(ad, action)
        return True

    if round(float(ad.get('confidence') or 0.0), 3) < min_cut_confidence:
        _mark_recut_review(ad, 'low_confidence' if hold_for_review else None)
        return False

    _mark_recut_accepted(ad, action)
    return True


def _classify_candidate_ad(
    ad: dict,
    action: str,
    *,
    fp_spans: list[tuple[float, float]],
    min_cut_confidence: float,
    hold_for_review: bool,
) -> bool:
    """Mutate ``ad`` with its initial single-pass decision; return True when it should be cut."""
    if is_keep_like(action):
        ad['action_applied'] = action
        ad['was_cut'] = False
        ad['validation_decision'] = 'keep'
        return False

    if _overlaps_fp(float(ad['start']), float(ad['end']), fp_spans):
        ad['was_cut'] = False
        ad['validation_decision'] = 'rejected'
        ad['rejection_reason'] = 'user_false_positive'
        return False

    if round(float(ad.get('confidence') or 0.0), 3) < min_cut_confidence:
        ad['was_cut'] = False
        ad['validation_decision'] = 'review'
        if hold_for_review:
            ad['held_for_review'] = True
            ad['hold_reason'] = 'low_confidence'
        return False

    ad['action_applied'] = _cut_action(action)
    ad['validation_decision'] = 'accept'
    return True


def filter_single_pass_candidates(
    candidate_ads: list[dict],
    false_positives: list[dict] | None,
    min_cut_confidence: float,
    hold_for_review: bool,
    segment_actions: dict[str, str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Apply minimal deterministic filtering using the action map, false-positive overlaps, and confidence threshold.

    Returns ``(ads_to_remove, all_ads_with_validation)``.
    """
    fp_spans = _valid_spans(false_positives)
    ads_to_remove: list[dict] = []
    all_ads: list[dict] = []

    for ad in candidate_ads:
        action = effective_resolved_action(ad, segment_actions) or DEFAULT_SEGMENT_ACTION
        if _classify_candidate_ad(
            ad,
            action,
            fp_spans=fp_spans,
            min_cut_confidence=min_cut_confidence,
            hold_for_review=hold_for_review,
        ):
            ads_to_remove.append(ad)
        all_ads.append(ad)

    ads_to_remove.sort(key=lambda a: (a['start'], a['end']))
    all_ads.sort(key=lambda a: (a['start'], a['end']))
    return ads_to_remove, all_ads


def filter_single_pass_recut_ads(
    candidate_ads: list[dict],
    *,
    episode_duration: float,
    false_positives: list[dict] | None,
    confirmed_corrections: list[dict] | None,
    min_cut_confidence: float,
    hold_for_review: bool,
    segment_actions: dict[str, str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Deterministically apply user overrides, holds, and category actions on a single-pass recut.

    Never merges markers, rewrites confidence via heuristics, or extends boundaries.
    Returns ``(ads_to_remove, all_ads_with_validation)``.
    """
    fp_spans = _valid_spans(false_positives)
    ads_to_remove: list[dict] = []
    all_ads: list[dict] = []

    for raw_ad in candidate_ads:
        ad = raw_ad.copy()
        bounds = _clamp_bounds(ad['start'], ad['end'], episode_duration)
        if bounds is None:
            continue
        ad['start'], ad['end'] = bounds

        action = effective_resolved_action(ad, segment_actions) or DEFAULT_SEGMENT_ACTION
        if _classify_recut_ad(
            ad,
            action,
            episode_duration=episode_duration,
            fp_spans=fp_spans,
            confirmed_corrections=confirmed_corrections,
            min_cut_confidence=min_cut_confidence,
            hold_for_review=hold_for_review,
        ):
            ads_to_remove.append(ad)
        all_ads.append(ad)

    ads_to_remove.sort(key=lambda a: (a['start'], a['end']))
    all_ads.sort(key=lambda a: (a['start'], a['end']))
    return ads_to_remove, all_ads


def _classify_llm_failure(last_error: Exception | None, model: str | None) -> dict:
    last_err_type = type(last_error).__name__ if last_error else 'Unknown'
    last_err_status = getattr(last_error, 'status_code', None)
    limit_exceeded = is_limit_exceeded_error(last_error) if last_error else False
    rate_limit_error = is_rate_limit_error(last_error) if last_error else False
    rate_limited_hold = isinstance(last_error, ProviderRateLimitedError)
    provider_rejected = is_permanent_request_rejection_status(last_err_status)
    not_found = is_not_found_error(last_error) if last_error else False

    if limit_exceeded or not rate_limit_error:
        detail = f": {last_error}" if last_error else ""
    else:
        detail = ": provider rate limit reached"
    error_msg = f"Single-pass detection failed (last error: {last_err_type}"
    if last_err_status:
        error_msg += f" HTTP {last_err_status}"
    error_msg += f"{detail})"
    if not_found:
        error_msg += (
            f" model '{model}' not found on provider '{get_effective_provider()}'"
        )

    return {
        'ads': [],
        'status': 'failed',
        'error': redact_log_text(error_msg),
        'retryable': (
            not not_found
            and not limit_exceeded
            and not rate_limited_hold
            and not provider_rejected
            and (is_retryable_error(last_error) if last_error else False)
        ),
        'limit_exceeded': limit_exceeded,
        'rate_limited_hold': rate_limited_hold,
        'retry_after_seconds': getattr(last_error, 'retry_after_seconds', None),
        'provider_key': getattr(last_error, 'provider_key', None),
        'credential_slot': getattr(last_error, 'credential_slot', 'primary'),
        'manual': getattr(last_error, 'manual', False),
        'connectivity': is_connectivity_error(last_error) if last_error else False,
        'last_error_type': last_err_type,
        'last_error_status': last_err_status,
        'provider_rejected': provider_rejected,
    }


def _log_diarization_debug_summary(
    slug: str,
    episode_id: str,
    diarization,
    segments: list[dict],
) -> None:
    """Emit the full per-speaker breakdown at DEBUG level for run-log inspection."""
    if diarization is None or not logger.isEnabledFor(logging.DEBUG):
        return
    seg_speakers = diarization.segment_speakers or []
    cue_counts: dict[str, int] = {}
    word_counts: dict[str, int] = {}
    unassigned = 0
    for idx, spk in enumerate(seg_speakers):
        if spk is None:
            unassigned += 1
            continue
        cue_counts[spk] = cue_counts.get(spk, 0) + 1
        text = (segments[idx].get('text') or '') if idx < len(segments) else ''
        word_counts[spk] = word_counts.get(spk, 0) + len(text.split())
    cached = bool((diarization.stats or {}).get('cached'))
    total_segs = len(seg_speakers)
    lines = [
        f"[{slug}:{episode_id}] Single-pass diarization speaker summary "
        f"({len(diarization.speakers)} speakers, {unassigned}/{total_segs} unassigned, "
        f"cached={cached}):"
    ]
    for spk in diarization.speakers:
        lines.append(
            f"  {spk.speaker_id}: {_fmt_mmss(spk.total_seconds)} "
            f"({spk.share * 100:.1f}%, {spk.turn_count} turns, "
            f"{cue_counts.get(spk.speaker_id, 0)} cues, "
            f"{word_counts.get(spk.speaker_id, 0)} words)"
        )
    logger.debug("\n".join(lines))


def _resolve_diarization(
    segments: list[dict],
    *,
    slug: str,
    episode_id: str,
    db,
    audio_path=None,
    audio_matches_transcript: bool = True,
    cancel_event=None,
):
    """Load cached diarization matching segments, else compute & persist if audio matches."""
    if not resolve_single_pass_diarization_enabled(db):
        return None

    seg_hash = speaker_diarizer.segments_fingerprint(segments)

    if db is not None and slug and episode_id and hasattr(db, 'get_diarization'):
        try:
            stored = db.get_diarization(slug, episode_id)
        except Exception as exc:
            logger.warning(f"[{slug}:{episode_id}] Could not read cached diarization: {exc}")
            stored = None
        cached = speaker_diarizer.DiarizationSummary.from_dict(
            stored,
            expected_segments_hash=seg_hash,
            expected_segment_count=len(segments),
        )
        if cached is not None:
            logger.info(
                f"[{slug}:{episode_id}] Single-pass diarization: "
                f"reused {len(cached.speakers)} cached speakers"
            )
            resolved = speaker_diarizer.DiarizationSummary(
                segment_speakers=cached.segment_speakers,
                speakers=cached.speakers,
                stats={**cached.stats, 'cached': True},
            )
            _log_diarization_debug_summary(slug, episode_id, resolved, segments)
            return resolved

    if not audio_path:
        return None
    if not audio_matches_transcript:
        logger.info(
            f"[{slug}:{episode_id}] Single-pass diarization skipped: "
            "audio was freshly downloaded for a reused transcript (potential DAI mismatch)"
        )
        return None

    duration_hint = float(segments[-1].get('end') or 0.0)
    active_ctx = run_context.current()
    if active_ctx is not None:
        with active_ctx.timing.measure('diarization'):
            result = speaker_diarizer.diarize_segments(
                audio_path,
                segments,
                cancel_event=cancel_event,
                slug=slug,
                episode_id=episode_id,
                duration_hint=duration_hint,
            )
    else:
        result = speaker_diarizer.diarize_segments(
            audio_path,
            segments,
            cancel_event=cancel_event,
            slug=slug,
            episode_id=episode_id,
            duration_hint=duration_hint,
        )

    if result is not None:
        if db is not None and slug and episode_id and hasattr(db, 'save_diarization'):
            try:
                db.save_diarization(slug, episode_id, result.to_dict(segments_hash=seg_hash))
            except Exception as exc:
                logger.warning(f"[{slug}:{episode_id}] Could not persist diarization: {exc}")
        st = result.stats
        logger.info(
            f"[{slug}:{episode_id}] Single-pass diarization: "
            f"{st['speaker_count']} speakers in {st['total_seconds']:.2f}s "
            f"(inf={st['inference_seconds']:.2f}s, device={st['device']})"
        )
        _log_diarization_debug_summary(slug, episode_id, result, segments)
    return result


def detect_episode(
    ctx,
    segments: list[dict],
    *,
    db,
    sponsor_service,
    ad_detector,
    audio_path=None,
    audio_matches_transcript: bool = True,
    diarization=None,
    progress_callback=None,
    cancel_event=None,
) -> dict:
    """Run single-pass strict-schema ad detection over an entire episode transcript."""
    slug = getattr(ctx, 'slug', '') or ''
    episode_id = getattr(ctx, 'episode_id', '') or ''

    if not segments:
        return {
            'status': 'success',
            'ads': [],
            'detection_stats': {'claude_matches': 0, 'single_pass': True},
        }

    if progress_callback:
        progress_callback('detecting', 50)

    try:
        live = live_route_params('detection')
        model = live.model or ad_detector.get_model()
        provider = live.provider
        credential_slot = live.credential_slot
        llm_timeout = live.timeout
        max_retries = live.max_retries
        max_tokens, temperature, reasoning = resolve_stage_tunables(
            'detection', provider=provider, model=model
        )
        client = ad_detector._client_for_pass(PASS_AD_DETECTION_1, live.route)
    except ModelNotConfiguredError as exc:
        logger.error(f"[{slug}:{episode_id}] Single-pass model not configured: {exc}")
        return {
            'ads': [],
            'status': 'failed',
            'error': redact_log_text(str(exc)),
            'retryable': False,
            'model_not_configured': True,
        }

    if diarization is None:
        diarization = _resolve_diarization(
            segments,
            slug=slug,
            episode_id=episode_id,
            db=db,
            audio_path=audio_path,
            audio_matches_transcript=audio_matches_transcript,
            cancel_event=cancel_event,
        )

    system_prompt = get_single_pass_system_prompt(db)
    historical_context = build_historical_ads_context(slug, segments, db, sponsor_service)
    user_prompt = build_user_prompt(ctx, segments, historical_context, diarization=diarization)

    log_assembled_system_prompt(slug, episode_id, system_prompt, label='Single-pass System')
    log_assembled_system_prompt(slug, episode_id, user_prompt, label='Single-pass User')

    response_format = {
        'type': 'json_schema',
        'json_schema': {
            'name': 'ad_detection',
            'strict': True,
            'schema': SINGLE_PASS_JSON_SCHEMA,
        },
    }
    logger.info(
        f"[{slug}:{episode_id}] Single-pass detection: {len(segments)} segments, "
        f"model={model}, provider={provider}"
    )

    response, last_error = call_llm_for_window(
        llm_client=client,
        model=model,
        system_prompt=system_prompt,
        prompt=user_prompt,
        llm_timeout=llm_timeout,
        max_retries=max_retries,
        max_tokens=max_tokens,
        temperature=temperature,
        reasoning_effort=reasoning,
        slug=slug,
        episode_id=episode_id,
        window_label='Single-pass',
        pass_name=PASS_AD_DETECTION_1,
        phase_key='detection',
        provider=provider,
        credential_slot=credential_slot,
        stage_tunable_prefix='detection',
        response_format=response_format,
    )

    if response is None:
        return _classify_llm_failure(last_error, model)

    response_text = getattr(response, 'content', '')
    try:
        ads = parse_and_resolve_segments(
            response_text,
            segments,
            slug=slug,
            episode_id=episode_id,
            db=db,
            ad_detector=ad_detector,
        )
    except (ValueError, json.JSONDecodeError) as exc:
        logger.error(f"[{slug}:{episode_id}] Single-pass strict JSON parse failed: {exc}")
        return {
            'ads': [],
            'status': 'failed',
            'error': redact_log_text(f"Strict JSON schema parse error: {exc}"),
            'retryable': True,
            'raw_response': response_text,
        }

    detection_stats = {
        'claude_matches': len(ads),
        'single_pass': True,
    }
    if diarization is not None:
        detection_stats['diarization'] = diarization.stats

    return {
        'status': 'success',
        'ads': ads,
        'raw_response': response_text,
        'detection_stats': detection_stats,
    }
