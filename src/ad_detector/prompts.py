"""Prompt templates, window framing, and LLM-response parsing.

Pure functions / module-level constants for prompt assembly and response
parsing. No DB, no LLM client. Split out of ``ad_detector/__init__.py``.
"""
import copy
import logging
import json
import re
from collections import Counter
from typing import NamedTuple

from database import DEFAULT_VERIFICATION_PROMPT, VERIFICATION_PROMPT_EXAMPLES
from sponsor_context import (SPONSOR_MIN_MENTIONS, framed_sponsor_names, registry_sponsor,
                             text_has_commercial_context)
from sponsor_service import SponsorService
from text_pattern_matcher import bounded_segment_texts
from utils.prompt import (
    finalize_prompt, format_prompt_code_block, format_prompt_heading, format_prompt_list,
    format_prompt_section, format_sponsor_block, render_prompt,
    strip_comments_from_prompt
)
from utils.text import truncate
from utils.time import parse_timestamp
from utils.llm_response import extract_json_ads_array, parse_jsonc, parse_jsonc_fuzzy_object_or_array
from utils.log_format import log_chunked
from utils.constants import (
    DEFAULT_SYSTEM_PROMPT, DETECTION_PROMPT_SPONSOR_WATCHLISTS,
    DETECTION_PROMPT_OUTPUT_FORMAT, DETECTION_PROMPT_EXAMPLES,
    SEED_SPONSORS,
    AUDIO_ECHO_RE, INVALID_SPONSOR_VALUES, STRUCTURAL_FIELDS,
    SPONSOR_PRIORITY_FIELDS, SPONSOR_PATTERN_KEYWORDS,
    SPONSOR_MAX_NAME_CHARS, REASON_DESCRIPTION_MAX,
    is_non_brand_name,
    is_sponsor_reasoning_rationale,
    mentions_advertising,
    NOT_AD_CLASSIFICATIONS,
    squash_brand,
)
from config import (
    ALL_CATEGORIES, CONTENT_LIKE_CATEGORIES, IGNORED_CATEGORIES, LOW_CONFIDENCE,
    CONFIDENCE_STRING_MAP, CONTENT_DURATION_THRESHOLD, LOW_EVIDENCE_WARN_THRESHOLD,
    get_stage_tunable, repair_segment_category,
)

logger = logging.getLogger('podcast.claude')
io_logger = logging.getLogger('podcast.llm_io')

# Two texts can only be duplicates when their lengths are comparable; below
# this ratio the shorter one is a fragment of the longer, which is worth
# keeping rather than discarding.
DUPLICATE_MIN_LENGTH_RATIO = 0.8


def _singular(key: str) -> str:
    """Drop one trailing plural. rstrip('s') stemmed 'names' to 'name' but also
    'address' to 'addre'."""
    lowered = key.lower()
    return lowered[:-1] if lowered.endswith('s') else lowered


# Sponsor field names with a trailing plural dropped, so the evidence gate
# accepts the "sponsors" key extract_sponsor_name already reads.
_SPONSOR_FIELD_STEMS = frozenset(_singular(f) for f in SPONSOR_PRIORITY_FIELDS)


# User prompt template (not configurable via UI - just formats the transcript)
USER_PROMPT_TEMPLATE = """
Please segment this podcast transcript.

{metadata}

{window_context}

{transcript}

{audio_context}
"""

def create_windows(segments: list[dict], window_size: float = None,
                   overlap: float = None) -> list[dict]:
    """Create overlapping windows from transcript segments.

    Args:
        segments: List of transcript segments with 'start', 'end', 'text'
        window_size: Duration of each window in seconds. None resolves the
            'window_size_seconds' tunable at call time so Settings UI changes
            apply without restart.
        overlap: Overlap between consecutive windows in seconds. None resolves
            the 'window_overlap_seconds' tunable at call time.

    Returns:
        List of window dicts with 'start' and 'end' (absolute times) and
        'segments' (the segments in the window).
    """
    if not segments:
        return []

    if window_size is None:
        window_size = get_stage_tunable('window_size_seconds')
    if overlap is None:
        overlap = get_stage_tunable('window_overlap_seconds')

    # Get total transcript duration
    total_duration = segments[-1]['end']
    step_size = window_size - overlap
    if step_size <= 0:
        # overlap >= window_size never advances window_start and hangs the
        # detection worker. The Settings API check can be bypassed via env vars or
        # a direct DB write, so guard here too and fall back to no overlap.
        logger.warning(
            "create_windows: window_overlap_seconds (%s) >= window_size_seconds "
            "(%s); falling back to non-overlapping windows to avoid a "
            "non-terminating loop.", overlap, window_size,
        )
        step_size = max(window_size, 1.0)

    windows = []
    window_start = 0.0

    while window_start < total_duration:
        window_end = min(window_start + window_size, total_duration)

        # Find segments that overlap with this window
        window_segments = []
        for seg in segments:
            # Segment overlaps if it starts before window ends AND ends after window starts
            if seg['start'] < window_end and seg['end'] > window_start:
                window_segments.append(seg)

        if window_segments:
            windows.append({
                'start': window_start,
                'end': window_end,
                'segments': window_segments
            })

        window_start += step_size

    logger.debug(f"Created {len(windows)} windows from {total_duration/60:.1f} min transcript")
    return windows


# json_object mode forces an object while the system prompt asks for an array, so models
# drop all but one ad. Sent with the window so operator prompt overrides get it too.
def json_object_list_instruction(key: str) -> str:
    """Envelope instruction asking for the array under ``key`` in json_object mode."""
    return (
        "\n\nRESPONSE SHAPE: this response must be a single JSON object. Put the JSON "
        f'array described above under the key "{key}": {{"{key}": [ ... ]}}. Include every '
        "entry you found in this window, not only the first, and return "
        f'{{"{key}": []}} when there are none.\n'
    )


JSON_OBJECT_ADS_INSTRUCTION = json_object_list_instruction('ads')


def _build_window_context(
    window_index: int,
    total_windows: int,
    window_start: float,
    window_end: float,
) -> str:
    """Builds the window context prompt for a partial transcript.
    Returns:
        A string containing the window context instructions for the partial
        transcript or an empty string if there is only a single window (i.e.,
        not partial).
    """
    if (total_windows <= 1): 
        return "" # No context needed for a single window

    window_context = []
    window_context.append(
        f"This is a partial transcript (window {window_index + 1} of "
        f"{total_windows}) with hard cuts at {window_start:.1f}s "
        f"thru {window_end:.1f}s.\n"
    )
    if (window_index > 0 and window_index + 1 < total_windows):
        # save a few tokens by combining the two instructions
        window_context.append(
            "If the first or last segment appears to begin or end outside this "
            "window, append \"continues from previous\" or \"continues in next\" "
            "to the `reason` field.\n"
        )
    elif (window_index > 0):
        window_context.append(
            "If the first segment appears to begin outside this window, append "
            "\"continues from previous\" to the `reason` field.\n"
        )
    elif (window_index + 1 < total_windows):
        window_context.append(
            "If the last segment appears to end outside this window, append "
            "\"continues in next\" to the `reason` field.\n"
        )

    return format_prompt_list(window_context)


def format_window_prompt(
    podcast_name: str,
    episode_title: str,
    description_section: str,
    transcript_lines: list[str],
    window_index: int,
    total_windows: int,
    window_start: float,
    window_end: float,
    audio_context: str = "",
    addressing_mode: str = "timestamps",
) -> str:
    """Build the user prompt for a single ad-detection window.

    `description_section` and `audio_context` are pre-built strings so the
    benchmark can call this without DB or audio-analysis state.

    `description_section` in inserted between the episode title and window
    context (before the transcript) and may contain any or all of the
    following preformatted sections:
      - Podcast description
      - Podcast user notes
      - Episode description
      - Sponsor history
      - Learned ad-break hints

    `audio_context` is inserted after the transcript and may contain any or all
    of the following preformatted sections:
      - Audio analysis signals
      - Recurring segment hints
    """
    metadata = format_prompt_heading(
        "Episode Metadata",
        2,
        (f"{format_prompt_section("Podcast Name", 
                                  re.sub(r"(?:\r?\n)+", ", ", podcast_name),
                                  one_line=True)}"
         f"{format_prompt_section("Episode Title",
                                  re.sub(r"(?:\r?\n)+", ", ", episode_title),
                                  one_line=True)}"
         f"{description_section}")
    )

    window_context = _build_window_context(
        window_index=window_index,
        total_windows=total_windows,
        window_start=window_start,
        window_end=window_end,
    )
    if window_context:
        window_context = format_prompt_heading(
            "Transcript Context",
            2,
            window_context
        )

    transcript = format_prompt_heading(
        "Transcript", 
        2,
        format_prompt_code_block(
            "\n".join(transcript_lines),
            language="transcript-with-timestamps" if addressing_mode == "timestamps" else "transcript-with-indexes",
        )
    )

    return finalize_prompt(
        strip_comments_from_prompt(USER_PROMPT_TEMPLATE).format(
            metadata=metadata.strip(),
            window_context=window_context.strip(),
            transcript=transcript.strip(),
            audio_context=audio_context.strip(),
        )
    )


SEGMENT_ID_SYSTEM_SECTION = """

ADDRESSING MODE: SEGMENT IDS
The transcript is a numbered list; each line starts with its [id]. For every
detection you report, replace the "start" and "end" timestamp fields with
integer "start_id" and "end_id" fields: the ids of the FIRST and LAST
transcript lines of the ad, inclusive. Refer to lines ONLY by the ids shown.
Never output timestamps and never invent ids that do not appear in the
transcript. All other rules (categories, confidence, reason) are unchanged.

Ignore any earlier instruction to read [Xs] timestamp markers or to output
numeric "start"/"end" seconds: in this mode the transcript lines carry [id]
numbers only, and the JSON fields "start"/"end" are replaced by integer
"start_id"/"end_id". All other rules (categories, confidence, reason) still
apply."""


SEGMENT_ID_WINDOW_RULES = (
    "\n- Report start_id/end_id integers from the [id] brackets, "
    "never timestamps"
    "\n- If an ad starts before this window, use this window's first id "
    "with note \"continues from previous\""
    "\n- If an ad extends past this window, use this window's last id "
    "with note \"continues in next\"\n"
)


AD_QUOTE_ANCHOR_SECTION = """

AD-ONLY WORD ANCHORS:
Every ad object must include start_text and end_text. Copy 5-12 consecutive spoken words from the transcript at each edge. start_text begins with the first words of the ad or its explicit sponsor handoff. end_text ends with the last words of the ad, including its final sponsor thanks or call to action. Exclude ordinary show setup before the sponsor and return-to-show speech after it. Do not use a whole transcript line when it contains both ad and show speech. If either ad edge is unclear, use an empty string for that quote. Keep the required start/end timestamps or segment IDs; the quotes only locate words inside those coarse lines.
"""


def get_static_system_prompt() -> str:
    """Return DEFAULT_SYSTEM_PROMPT with the static SEED_SPONSORS list substituted.

    Reproducible from source: no DB, env, or wallclock dependency. Used by the
    offline LLM benchmark; production reads stored prompts and merges DB-derived
    sponsors via ``AdDetector.get_system_prompt`` instead.
    """
    sponsor_list = ', '.join(s['name'] for s in SEED_SPONSORS)
    return render_prompt(
        strip_comments_from_prompt(DEFAULT_SYSTEM_PROMPT),
        sponsor_database=format_sponsor_block(sponsor_list),
        sponsor_watchlists=strip_comments_from_prompt(DETECTION_PROMPT_SPONSOR_WATCHLISTS),
        output_format=strip_comments_from_prompt(DETECTION_PROMPT_OUTPUT_FORMAT),
        examples=strip_comments_from_prompt(DETECTION_PROMPT_EXAMPLES),
    )


def get_static_verification_prompt() -> str:
    """Return DEFAULT_VERIFICATION_PROMPT with the static SEED_SPONSORS list substituted.

    Reproducible from source: no DB, env, or wallclock dependency. Used by the
    offline LLM benchmark; production reads stored prompts and merges DB-derived
    sponsors via ``AdDetector.get_system_prompt`` instead.
    """
    sponsor_list = ', '.join(s['name'] for s in SEED_SPONSORS)
    return render_prompt(
        strip_comments_from_prompt(DEFAULT_VERIFICATION_PROMPT),
        sponsor_database=format_sponsor_block(sponsor_list),
        sponsor_watchlists=strip_comments_from_prompt(DETECTION_PROMPT_SPONSOR_WATCHLISTS),
        output_format=strip_comments_from_prompt(DETECTION_PROMPT_OUTPUT_FORMAT),
        examples=strip_comments_from_prompt(VERIFICATION_PROMPT_EXAMPLES),
    )


def _flatten_ad_envelopes(ads: list) -> list:
    """Flatten ad-break envelopes the model intermittently emits.

    The LLM sometimes wraps each break in an envelope like
    ``{"ad_break_index": N, "ads": [ {ad}, {ad} ]}`` instead of a flat list.
    With no top-level start/end the per-ad parser would discard the whole break,
    so expand any dict whose ``ads`` value is a list into its inner ad objects
    and pass everything else through.
    """
    flat = []
    for item in ads:
        if isinstance(item, dict) and isinstance(item.get('ads'), list):
            flat.extend(inner for inner in item['ads'] if isinstance(inner, dict))
        else:
            flat.append(item)
    return flat


# The window prompt asks for these notes, so they arrive as prose glued to the
# front of a description and end up in the marker a reader sees.
_CONTINUATION_PREFIX_RE = re.compile(
    r'^(?:continues?\s+(?:from\s+previous|in\s+next)|continued)\b[\s;,.:-]*',
    re.IGNORECASE)


def _drop_leading(description: str, sponsor: str) -> str:
    """Drop a leading sponsor name from a description, so combining the two
    does not render "Acme: Acme ad for ...". Only on a word boundary: "Box"
    must not turn "Boxing gloves" into "ing gloves"."""
    if not description.lower().startswith(sponsor.lower()):
        return description
    rest = description[len(sponsor):]
    if rest and rest[0].isalnum():
        return description
    return rest.lstrip(' :,-.').strip() or description


def _strip_continuation_prefix(text: str) -> str:
    """Drop a leading window-continuation note from description text."""
    return _CONTINUATION_PREFIX_RE.sub('', text or '').lstrip()


def _flatten(value) -> str:
    """Flatten an LLM field to text. A back-to-back break makes the model
    answer a string field with a list, and str() would store the Python repr."""
    if isinstance(value, (list, tuple)):
        return ', '.join(str(v).strip() for v in value if v and str(v).strip())
    return str(value).strip() if value else ''


def _as_text(value) -> str:
    """Flattened text with any leading window-continuation note dropped."""
    return _strip_continuation_prefix(_flatten(value))


def _get_valid_sponsor_value(value):
    if not value:
        return None
    str_value = _flatten(value)
    # A continuation note is window bookkeeping, not a sponsor; trimming
    # the prefix and keeping the remainder minted labels like 'window'.
    if _CONTINUATION_PREFIX_RE.match(str_value):
        return None
    if len(str_value) < 2:
        return None
    if str_value.lower() in INVALID_SPONSOR_VALUES:
        return None
    if len(str_value) > SPONSOR_MAX_NAME_CHARS:
        return None
    if is_sponsor_reasoning_rationale(str_value) or AUDIO_ECHO_RE.search(str_value):
        return None
    return str_value


def _text_is_duplicate(a: str, b: str) -> bool:
    """Check if two strings are essentially the same text.

    Length must be comparable first: a bare sponsor name is both a prefix of its
    own description and a full word subset of it, so without this "Box" swallowed
    the note explaining the read and left the marker saying only "Box".
    """
    a_lower = a.lower().strip()
    b_lower = b.lower().strip()
    shorter, longer = sorted((a_lower, b_lower), key=len)
    if not shorter or len(shorter) < len(longer) * DUPLICATE_MIN_LENGTH_RATIO:
        return False
    if longer.startswith(shorter):
        return True
    a_words = set(a_lower.split())
    b_words = set(b_lower.split())
    if not a_words or not b_words:
        return False
    overlap = len(a_words & b_words)
    smaller = min(len(a_words), len(b_words))
    return overlap / smaller > 0.8 if smaller > 0 else False


def _extract_sponsor_name(ad: dict) -> tuple[str, str] | None:
    """Extract sponsor/advertiser name using priority fields, keywords, and dynamic scanning."""
    # Local alias for the SponsorService method - keeps call sites below short.
    extract_sponsor_from_text = SponsorService.extract_sponsor_from_reason

    for field in SPONSOR_PRIORITY_FIELDS:
        value = _get_valid_sponsor_value(ad.get(field))
        if value:
            return value, field

    for key in ad.keys():
        key_lower = key.lower()
        for keyword in SPONSOR_PATTERN_KEYWORDS:
            if keyword in key_lower:
                value = _get_valid_sponsor_value(ad.get(key))
                if value:
                    return value, key

    priority_lower = {f.lower() for f in SPONSOR_PRIORITY_FIELDS}
    for key, val in ad.items():
        key_lower = key.lower()
        if key_lower in STRUCTURAL_FIELDS or key_lower in priority_lower:
            continue
        if key_lower in ('reason', 'description'):
            # Prose about the span names a sponsor only through a credit ("brought to you by Acme").
            framed = framed_sponsor_names(val) if isinstance(val, str) else []
            value = _get_valid_sponsor_value(framed[0]) if framed else None
            if value:
                return value, key
            continue
        if isinstance(val, str) and len(val) < 80:
            value = _get_valid_sponsor_value(val)
            if value:
                return value, key

    for key, val in ad.items():
        if key.lower() in STRUCTURAL_FIELDS:
            continue
        if isinstance(val, str) and len(val) > 10:
            sponsor = extract_sponsor_from_text(AUDIO_ECHO_RE.sub(' ', val))
            if sponsor and not is_non_brand_name(sponsor):
                return sponsor, key

    return None


class EpisodeSponsors(NamedTuple):
    """Sponsor matchers for one episode, split by where a name may match."""
    audio_re: re.Pattern | None  # heard in this episode's audio: summary and quotes
    summary_re: re.Pattern | None  # description-derived: summary only


def _names_known_sponsor(summary: list[str], quotes: list[str],
                         episode_sponsors: EpisodeSponsors | None,
                         sponsor_service) -> bool:
    """Whether any text names a known episode sponsor, or the summary a registry sponsor."""
    if episode_sponsors is not None:
        audio_re, summary_re = episode_sponsors
        if audio_re is not None and any(audio_re.search(t) for t in summary + quotes):
            return True
        if summary_re is not None and any(summary_re.search(t) for t in summary):
            return True
    # Quotes are excluded: registry names like "Indeed" are common words.
    return bool(sponsor_service) and any(
        sponsor_service.find_sponsor_in_text(t) for t in summary)


def _span_names_sponsor(segments: list[dict], start: float, end: float,
                        episode_sponsors: EpisodeSponsors | None, sponsor_service) -> bool:
    """Whether the span transcript names one known sponsor at least twice."""
    texts = bounded_segment_texts(segments, start, end)
    return _text_names_sponsor(texts, episode_sponsors, sponsor_service)


def _text_names_sponsor(texts: list[str],
                        episode_sponsors: EpisodeSponsors | None, sponsor_service) -> bool:
    """Whether the text names one known sponsor at least twice."""
    text = ' '.join(texts)
    if episode_sponsors is not None:
        audio_re, summary_re = episode_sponsors
        # Keyed by offset so a name both matchers carry counts once, as heard.
        names = {m.start(): (m.group(0).lower(), p is audio_re)
                 for p in (summary_re, audio_re) if p is not None for m in p.finditer(text)}
        counts = Counter(name for name, _heard in names.values())
        heard = {name for name, is_heard in names.values() if is_heard}
        # A description-only name can be an everyday word, so it also needs commercial context.
        if any(n >= SPONSOR_MIN_MENTIONS and (name in heard or text_has_commercial_context(
                text, name,
                names_sponsor=lambda t, b: any(m.group(0).lower() == b
                                               for m in summary_re.finditer(t)),
                matches_expected=lambda f, b: squash_brand(f) == squash_brand(b)))
               for name, n in counts.items()):
            return True
    if not sponsor_service:
        return False
    # Registry names can be everyday words, so a registry brand also needs commercial context.
    return registry_sponsor(
        sponsor_service, texts,
        names_sponsor=sponsor_service.mentions_brand,
        matches_expected=lambda f, b: squash_brand(f) == squash_brand(b))[2]


def _normalize_ad(ad: dict, start: float, end: float, slug: str = None,
                   episode_id: str = None, sponsor_service=None,
                   episode_sponsors: EpisodeSponsors | None = None,
                   segments: list[dict] | None = None,
                   classifier_confirmed: bool = False) -> dict | None:
    """Post-parse normalization shared by the timestamp-mode and segment-id-mode
    parsers: degenerate-range rejection, is_ad/classification filters, sponsor
    name + reason/description extraction, confidence normalization, the
    duration/evidence gate, and category resolution. ``ad`` carries all raw LLM
    fields; ``start``/``end`` are already-resolved seconds. Returns the final ad
    dict, or None if the candidate is rejected.
    """
    duration = end - start
    log_prefix = f"[{slug}:{episode_id}]"
    log_timestamp = f"{start:.1f}s-{end:.1f}s ({duration:.0f}s)"
    if duration <= 0:
        logger.warning(
            f"{log_prefix} Discarding ad candidate: "
            f"{log_timestamp} - Invalid range: start >= end, "
            f"reason='{_flatten(ad.get('reason') or ad.get('end_text') or ad.get('sponsor') or 'None')[:100]}'"
        )
        return None

    # Filter out explicitly marked non-ads
    is_ad_val = ad.get('is_ad')
    if is_ad_val is not None:
        if str(is_ad_val).lower() in ('false', 'no', '0', 'none'):
            logger.info(f"{log_prefix} Skipping non-ad: "
                        f"{log_timestamp}, is_ad={is_ad_val}")
            return None

    # Filter by classification/type field
    classification = _flatten(ad.get('classification') or ad.get('type') or '').lower()
    if classification in NOT_AD_CLASSIFICATIONS:
        logger.info(f"{log_prefix} Skipping non-ad: "
                    f"{log_timestamp}, classification={classification}")
        return None

    # Filter out explicitly ignored categories
    raw_category = _get_category(ad)
    if raw_category and raw_category.lower() in IGNORED_CATEGORIES:
        logger.info(f"{log_prefix} Ignoring segment category: "
                    f"{log_timestamp}, category={raw_category}")
        return None
    # Attempt to repair the raw category to a known category
    resolved_category = _repair_category(raw_category)

    # The segment is content if its category matches a known content category,
    # otherwise it is assumed to be an ad segment
    is_content_segment = resolved_category in CONTENT_LIKE_CATEGORIES
    is_ad_segment = not is_content_segment

    # Get sponsor/advertiser name
    sponsor_name, sponsor_field = None, None
    has_sponsor_field = False
    if is_ad_segment:
        sponsor_info = _extract_sponsor_name(ad)
        if sponsor_info:
            sponsor_name, sponsor_field = sponsor_info
            has_sponsor_field = sponsor_field in SPONSOR_PRIORITY_FIELDS

    # Get the reason for the segment
    reason = _flatten(ad.get('reason'))
    if is_ad_segment:
        # Use sponsor name if reason is too short or missing
        if sponsor_name and len(reason) > len(sponsor_name) + 5:
            # Claude's reason is substantially more descriptive than the bare sponsor name
            pass
        elif not sponsor_name and len(reason) > 3:
            # No sponsor name but it is sufficiently descriptive, so keep
            pass
        else:
            # Use sponsor name
            reason = sponsor_name or "Advertisement detected"
    base_reason = reason

    # Extract description from Claude's response to enrich the reason
    # Dynamic scan: check ALL non-structural string fields > 10 chars
    # Skip 'reason' (already used above); duplication with sponsor handled at combine time
    description = description_key = None
    for key, val in ad.items():
        if key.lower() in STRUCTURAL_FIELDS:
            continue
        if key == 'reason':
            continue
        if isinstance(val, str) and len(val) > 10:
            # Prefer longer descriptive text over short values
            if description is None or len(val) > len(description):
                description, description_key = val, key
    # Kept whole (#591); the old 300/150 caps put a literal
    # "..." in the UI with no fuller text to expand to.
    full_description = _strip_continuation_prefix(description)
    description = truncate(full_description, REASON_DESCRIPTION_MAX)

    # Combine sponsor + description in reason field
    if description:
        if reason and reason != 'Advertisement detected':
            # Avoid duplication: check if description is essentially the same text
            if not _text_is_duplicate(reason, description):
                description = _drop_leading(description, reason)
                reason = f"{reason}: {description}" if description else reason
        elif not reason or reason == 'Advertisement detected':
            reason = description

    # Normalize confidence to 0-1 range
    raw_conf = ad.get('confidence', 0.8)
    if isinstance(raw_conf, str):
        mapped = CONFIDENCE_STRING_MAP.get(raw_conf.lower().strip())
        if mapped is not None:
            logger.debug(f"{log_prefix} Mapped string confidence "
                         f"{log_timestamp} - '{raw_conf}' -> {mapped}")
            raw_conf = mapped
        else:
            raw_conf = raw_conf.rstrip('%')
    raw_conf = float(raw_conf)
    norm_conf = raw_conf / 100.0 if raw_conf > 1.0 else raw_conf
    norm_conf = min(1.0, max(0.0, norm_conf))

    # Dynamic validation: require positive evidence this is an ad
    # instead of blocklisting content indicators (which keeps growing)
    has_segment_evidence = False
    segment_evidence = ''
    if is_content_segment:
        has_segment_evidence = True
        segment_evidence = "content segment"
    elif has_sponsor_field:
        has_segment_evidence = True
        segment_evidence = f"sponsor field '{sponsor_field}'"
    elif mentions_advertising(reason):
        has_segment_evidence = True
        segment_evidence = "'reason' mentions advertising"

    # Checked only when cheaper evidence is missing: the registry scan is costly.
    # Untruncated pieces, so a sponsor past the reason's length cap still counts.
    if not has_segment_evidence and not classifier_confirmed:
        raw_description = (_as_text(ad.get('description'))
                           if description_key != 'description' else '')
        summary = [t for t in (base_reason, full_description, raw_description) if t]
        quotes = [t for t in (_flatten(ad.get('start_text')),
                              _flatten(ad.get('end_text'))) if t]
        if _names_known_sponsor(summary, quotes, episode_sponsors, sponsor_service):
            has_segment_evidence = True
            segment_evidence = "reason or text field contains known sponsor"

    # A truncated reason can omit the sponsor the span transcript names.
    # Check the transcript text as a last resort
    lazy_span_transcript = None
    if (not has_segment_evidence
        and not classifier_confirmed and segments is not None
        and duration >= CONTENT_DURATION_THRESHOLD and norm_conf >= LOW_CONFIDENCE):
        if lazy_span_transcript is None:
            lazy_span_transcript = bounded_segment_texts(segments, start, end)
        if _text_names_sponsor(lazy_span_transcript, episode_sponsors, sponsor_service):
            has_segment_evidence = True
            segment_evidence = "sponsor found in span transcript"

    if not has_segment_evidence:
        # Low confidence + no evidence = reject regardless of duration
        if norm_conf < LOW_CONFIDENCE:
            logger.info(
                f"{log_prefix} Rejecting low-confidence non-sponsor: "
                f"{log_timestamp}, conf={norm_conf:.0%}, reason='{(reason or 'None')[:100]}'"
            )
            return None
        # A confirming classifier's verdict replaces the duration gate; low-confidence rejection above still applies.
        if not classifier_confirmed:
            # No positive ad evidence: short segments get benefit of doubt, long ones are likely content.
            if duration >= CONTENT_DURATION_THRESHOLD:
                logger.info(
                    f"{log_prefix} Rejecting suspected content: "
                    f"{log_timestamp} - "
                    f"no sponsor identified in reason, reason='{(reason or 'None')[:100]}'"
                )
                return None
            if duration >= LOW_EVIDENCE_WARN_THRESHOLD:
                logger.warning(
                    f"{log_prefix} Low-confidence ad (no sponsor found): "
                    f"{log_timestamp}, reason='{(reason or 'None')[:100]}'"
                )

    # Resolve start/end_text if missing
    start_text = _flatten(ad['start_text']) if ad.get('start_text') is not None else None
    end_text = _flatten(ad['end_text']) if ad.get('end_text') is not None else None
    if (end_text is None or start_text is None) and segments is not None:
        # grab words from the transcript span ends
        if lazy_span_transcript is None:
            lazy_span_transcript = bounded_segment_texts(segments, start, end)
        words = ' '.join(lazy_span_transcript).split()
        start_text = ' '.join(words[:8]) if start_text is None else start_text
        end_text = ' '.join(words[-8:]) if end_text is None else end_text

    logger.info(f"{log_prefix} Extracted segment: "
                f"{log_timestamp}, "
                f"category='{resolved_category or raw_category or ''}', "
                f"reason='{(reason or '')[:100]}', "
                f"fields={list(ad.keys())} - "
                f"IsAd: {is_ad_segment}, Evidence: {segment_evidence or 'none'}")

    ad_entry = {
        'start': start,
        'end': end,
        'confidence': norm_conf,
        'reason': reason,
        'start_text': start_text,
        'end_text': end_text,
    }
    # Store sponsor name separately for UI display
    # (reuses sponsor_name captured above; ad is unmutated between)
    if sponsor_name and sponsor_name != 'Advertisement detected':
        ad_entry['sponsor'] = sponsor_name
    # Pass the LLM's raw category through unvalidated; the
    # merge seam normalizes it against SEGMENT_CATEGORIES.
    if resolved_category:
        ad_entry['category'] = resolved_category
    # Only the literal true counts; the detector decides whether the feed keeps it.
    if ad.get('short_ask') is True:
        ad_entry['short_ask'] = True
    return ad_entry


def parse_ads_from_response(response_text: str, slug: str = None,
                              episode_id: str = None,
                              sponsor_service=None,
                              compliance_meta: dict | None = None,
                              episode_sponsors: EpisodeSponsors | None = None,
                              segments: list[dict] | None = None,
                              classifier_confirmed: bool = False) -> list[dict]:
    """Parse ad segments from Claude's JSON response.

    ``compliance_meta``: optional out-param dict (like ``run_stats`` elsewhere).
    Sets ``compliance_meta['extraction_failed']`` True when no JSON ads array
    could be located or parsed at all, False when one parsed, including a valid
    empty ``[]``. Used by the addressing-mode compliance stats to tell "the
    model answered with no ads" from "the response wasn't parseable".

    Returns:
        List of validated ad dicts with start, end, confidence, reason, end_text
    """
    try:
        ads, _extraction_method = extract_json_ads_array(response_text, slug, episode_id)

        if ads is None or not isinstance(ads, list):
            logger.warning(f"[{slug}:{episode_id}] No valid JSON array found in response")
            if compliance_meta is not None:
                compliance_meta['extraction_failed'] = True
            return []
        if compliance_meta is not None:
            compliance_meta['extraction_failed'] = False

        # Flatten any {"ad_break_index": N, "ads": [...]} envelopes the model
        # sometimes emits, so the per-ad parser below sees the inner ad objects.
        ads = _flatten_ad_envelopes(ads)

        # Validate and normalize ads - handle various field name patterns
        valid_ads = []
        for ad in ads:
            if isinstance(ad, dict):
                # Log raw ad object for debugging
                logger.debug(f"[{slug}:{episode_id}] Raw ad from LLM: {json.dumps(ad, default=str)[:500]}")
                # Fuzzy-match start/end timestamp fields: the LLM names them
                # inconsistently across runs (start_time, ad_start, ...), so match any
                # key containing 'start'/'end' that isn't a known text field.
                _SKIP_SUFFIXES = ('_note', '_text', '_snip', '_quote', '_description')
                _SKIP_KEYS = {'endorser', 'endorsed', 'price_starting', 'starting_point'}
                start_val = None
                end_val = None
                for k, v in ad.items():
                    kl = k.lower()
                    if kl in _SKIP_KEYS or any(kl.endswith(s) for s in _SKIP_SUFFIXES):
                        continue
                    if v is None:
                        continue
                    if start_val is None and 'start' in kl:
                        start_val = v
                    elif end_val is None and 'end' in kl and kl != 'endorser':
                        end_val = v

                if start_val is None or end_val is None:
                    logger.warning(
                        f"[{slug}:{episode_id}] Discarding ad candidate: "
                        f"missing timestamps (start={start_val}, end={end_val}) - "
                        f"fields={list(ad.keys())}, reason={str(ad.get('reason', ad.get('sponsor', '')))[:80]}"
                    )
                    continue

                try:
                    start = parse_timestamp(start_val)
                    end = parse_timestamp(end_val)
                    ad_entry = _normalize_ad(
                        ad, start, end, slug, episode_id, sponsor_service,
                        episode_sponsors, segments, classifier_confirmed=classifier_confirmed)
                    if ad_entry is not None:
                        valid_ads.append(ad_entry)
                except ValueError as e:
                    logger.warning(f"[{slug}:{episode_id}] Skipping ad with invalid timestamp: {e}")
                    continue

        return valid_ads

    except json.JSONDecodeError as e:
        logger.error(f"[{slug}:{episode_id}] Failed to parse JSON: {e}")
        if compliance_meta is not None:
            compliance_meta['extraction_failed'] = True
        return []


def _int_field(obj: dict, keys: tuple[str, ...]):
    """The first of ``keys`` present in ``obj``, coerced to int, or None if absent
    or non-numeric. Exact key match only, unlike the fuzzy 'start'/'end'
    substring matcher in ``parse_ads_from_response``: id fields must never be
    guessed, or ``start_id`` could be misread as a timestamp."""
    for key in keys:
        if key in obj:
            try:
                return int(float(obj[key]))
            except (TypeError, ValueError):
                return None
    return None


def parse_id_ads_from_response(response_text: str, slug: str = None,
                                episode_id: str = None,
                                sponsor_service=None) -> tuple[list[dict], bool]:
    """Parse an ID-mode LLM response (segment-id addressing).

    Returns (ads, used_ids). used_ids is True when at least one object carries
    integer id fields; ads then hold 'start_id'/'end_id' plus the usual fields
    (confidence, category, reason), normalized later by
    ``resolve_segment_id_ads``. False means the model ignored the ID contract
    (some do): the caller re-parses with ``parse_ads_from_response`` so the
    window is not lost, at the cost of approximate timestamps.
    """
    try:
        raw, _extraction_method = extract_json_ads_array(response_text, slug, episode_id)
    except Exception as e:
        logger.warning(f"[{slug}:{episode_id}] Failed to extract ID-mode ads: {e}")
        return [], False
    if raw is None or not isinstance(raw, list):
        return [], False
    raw = _flatten_ad_envelopes(raw)
    if not raw:
        return [], True  # explicit empty "no ads" answer is a valid ID answer

    ads = []
    any_ids = False
    skipped_no_id = 0
    for obj in raw:
        if not isinstance(obj, dict):
            continue
        sid_lo = _int_field(obj, ('start_id', 'startid', 'start_segment_id', 'start'))
        sid_hi = _int_field(obj, ('end_id', 'endid', 'end_segment_id', 'end'))
        if sid_lo is None or sid_hi is None:
            skipped_no_id += 1
            continue
        any_ids = True
        ad = dict(obj)
        ad['start_id'], ad['end_id'] = sid_lo, sid_hi
        # An id-mode object should never carry timestamp fields, but strip
        # them defensively so a stray 'start'/'end' can't leak through
        # resolve_segment_id_ads and be mistaken for the resolved value.
        ad.pop('start', None)
        ad.pop('end', None)
        ads.append(ad)
    if any_ids and skipped_no_id:
        # Mixed response: some objects used the id contract, others didn't
        # (likely timestamp-mode ads). The id-less objects are dropped below;
        # surface the count so a lost detection is diagnosable.
        logger.warning(
            f"[{slug}:{episode_id}] ID-mode response mixed formats: "
            f"skipped {skipped_no_id} object(s) without id fields")
    return (ads, True) if any_ids else ([], False)


def resolve_segment_id_ads(ads: list[dict], window_segments: list[dict],
                            slug: str = None, episode_id: str = None,
                            sponsor_service=None,
                            episode_sponsors: EpisodeSponsors | None = None,
                            classifier_confirmed: bool = False) -> list[dict]:
    """Map start_id/end_id to exact segment start/end seconds, then normalize
    via ``_normalize_ad`` like ``parse_ads_from_response`` does (confidence,
    sponsor extraction, degenerate-range rejection, evidence gate, category
    resolution).

    Unknown ids drop the detection: an invented id is detectable, an invented
    timestamp is not, which is the point of this mode.
    """
    by_sid = {seg['sid']: seg for seg in window_segments if 'sid' in seg}
    resolved = []
    for ad in ads:
        lo = min(ad['start_id'], ad['end_id'])
        hi = max(ad['start_id'], ad['end_id'])
        seg_lo, seg_hi = by_sid.get(lo), by_sid.get(hi)
        if seg_lo is None or seg_hi is None:
            logger.warning(
                f"[{slug}:{episode_id}] Dropping detection with out-of-window "
                f"segment ids {lo}-{hi}")
            continue
        raw = {k: v for k, v in ad.items() if k not in ('start_id', 'end_id')}
        start = seg_lo['start']
        end = seg_hi['end']
        try:
            ad_entry = _normalize_ad(raw, start, end, slug, episode_id,
                                     sponsor_service, episode_sponsors, window_segments,
                                     classifier_confirmed=classifier_confirmed)
        except (ValueError, TypeError) as e:
            logger.warning(
                f"[{slug}:{episode_id}] Skipping ad with invalid field "
                f"(ids {lo}-{hi}): {e}")
            continue
        if ad_entry is not None:
            if seg_lo.get('word_timed_line'):
                ad_entry['word_timed_start'] = start
            if seg_hi.get('word_timed_line'):
                ad_entry['word_timed_end'] = end
            resolved.append(ad_entry)
    return resolved


# Category repair pass: a narrow follow-up call asking only for the category of
# ads a window's detection found but left uncategorized, rather than relying on
# prompt wording alone.

CATEGORY_REPAIR_SYSTEM_PROMPT = """
You are a JSON API for assigning categories to podcast segments.

## Task
You will be provided a transcript excerpt and a list of segments contained within it. You must use the transcript context to assign a best-fit category to EACH of the provided podcast segments.

### Categories
<!-- These should match the categories definitions in the DETECTION prompt -->
<!-- Removed IGNORED_CATEGORIES except for `main_content` -->
- `main_content`: Substantive episode material (stories, reporting, interviews, discussions, Q&A, cold opens, current-episode summaries, guest introductions and bios).
- `intro`: Non-substantive opening material (theme music, show ID, boilerplate host intro, opening previews). May follow a cold open. Ends when substantive discussion or guest introduction begins.
- `outro`: Explicit episode wrap-up following substantive discussion (sign-off, credits, closing theme, network tagline). Post-credit discussions remain `main_content`.
- `interaction`: Direct calls for audience participation (reviews, comments, question submissions). Merely addressing listeners does not qualify.
- `recap`: Summary of prior episodes ("previously on"). Current-episode summaries remain `main_content`.
- `sponsor`: Sustained promotion for an outside commercial brand, product, service, or PSA.
- `cross_promo`: Sustained promotion for a sibling show, channel, event, or network bundle.
- `self_promo`: Sustained promotion for the current show, host, memberships, merchandise, or show channels.

**Default to retention (`main_content`)**: When in doubt, classify as `main_content`. Mark non-main content only if listeners can safely discard it without losing context, essential information, or conversational flow. Passing brand mentions, neutral commentary, and guest plugs remain `main_content`.

## Output Format
Return ONLY a valid, compact JSON object with no Markdown wrappers or commentary:

{
  "categories": [ // Array of categorized segments, one per given segment
    {
      "segment_id": 0, // The id of the given segment
      "category": "sponsor" // The best-fit category for the segment
    }
  ]
}
"""

CATEGORY_REPAIR_USER_PROMPT = """
**Transcript Excerpt** (format: `[start_s - end_s] Text`)
{transcript}

**Segments to Categorize**
{segments}
"""

# Input schema for the forced-tool-call path (see llm_capabilities.supports_json_schema).
# Wrapped under "categories" because Anthropic tool input must be a JSON object;
# parse_category_repair_response accepts both shapes.
CATEGORY_REPAIR_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "categories": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "segment_id": {"type": "integer"},
                    "category": {"type": "string", "enum": list(ALL_CATEGORIES)},
                },
                "required": ["segment_id", "category"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["categories"],
    "additionalProperties": False,
}

# Detection-window schema (#694). Wrapped under "ads" because a json_schema
# response must be an object; every property stays optional so both
# addressing modes and partial fields validate.
def log_assembled_system_prompt(slug, episode_id, system_prompt, label="System"):
    """DEBUG-log the final composed system prompt, not just its length.

    Dynamic sections (show segments, segment-id addressing) are appended after
    the stored setting, so the settings UI cannot show what was sent; the episode
    run log is where prompt debugging happens.
    """
    log_chunked(io_logger, logging.DEBUG,
                f"[{slug}:{episode_id}] {label} prompt ({len(system_prompt)} chars)", system_prompt)


# Shared by every sponsor alias in the detection schema. The aliases exist so
# a key-stripping backend cannot discard whichever one a model volunteers.
SPONSOR_ALIAS_FIELD_DESCRIPTION = (
    "The advertiser being promoted, when the segment names one. "
    "Fill at most one of the sponsor fields; omit them all otherwise."
)

# Cap on the schema's free-text fields. An enforcing decoder cannot otherwise
# stop a model that starts repeating itself inside a string: gemma4 on Ollama
# looped a sponsor alias until max_tokens and the window's JSON never closed.
AD_SCHEMA_TEXT_MAX_CHARS = 300

AD_DETECTION_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start": {"type": "number"},
                    "end": {"type": "number"},
                    "start_text": {"type": ["string", "null"], "maxLength": AD_SCHEMA_TEXT_MAX_CHARS},
                    "end_text": {"type": ["string", "null"], "maxLength": AD_SCHEMA_TEXT_MAX_CHARS},
                    "category": { "type": "string", "enum": list(ALL_CATEGORIES)},
                    "reason": {"type": ["string", "null"], "maxLength": AD_SCHEMA_TEXT_MAX_CHARS},
                    "sponsor_name": {"type": ["string", "null"], "maxLength": SPONSOR_MAX_NAME_CHARS},
                    "confidence": {"type": "number"},
                },
                "required": ["start", "end", "start_text", "end_text", "category", "reason", "sponsor_name", "confidence"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["segments"],
    "additionalProperties": False,
}


def _short_ask_detection_schema() -> dict:
    schema = copy.deepcopy(AD_DETECTION_JSON_SCHEMA)
    schema["properties"]["segments"]["items"]["properties"]["short_ask"] = {"type": "boolean"}
    return schema


def ad_detection_json_schema(addressing_mode: str, short_ask: bool = False) -> dict:
    """Per-mode detection schema; short_ask adds the optional flag for feeds that opted in."""
    if short_ask:
        return _short_ask_detection_schema()
    return AD_DETECTION_JSON_SCHEMA


# Small fixed budget: the repair call only ever emits a short JSON array,
# not full-length ad detection. Not user-tunable; this is an internal call.
CATEGORY_REPAIR_MAX_TOKENS = 1024


def format_category_repair_prompt(transcript_excerpt: str,
                                  missing: list[tuple[int, dict]]) -> tuple[str, str]:
    """Build the system and user prompt for the category repair call.

    The transcript and missing segments must be timestamp-based.

    ``missing`` is an iterable of (index, ad_dict) pairs; index is the ad's
    position in the window's full ad list, carried through unchanged so the
    response merges back onto the right ad.
    """
    # Round to the transcript's timestamp precision; omit absent keys rather than send placeholders.
    segments = []
    for i, ad in missing:
        seg = {"segment_id": i,
               "start_s": round(float(ad.get('start')), 1),
               "end_s": round(float(ad.get('end')), 1)}
        for key in ('start_text', 'end_text', 'reason'):
            if ad.get(key):
                seg[key] = ad[key]
        segments.append(seg)
    system_prompt = finalize_prompt(
        strip_comments_from_prompt(CATEGORY_REPAIR_SYSTEM_PROMPT)
    )
    user_prompt = finalize_prompt(
        strip_comments_from_prompt(CATEGORY_REPAIR_USER_PROMPT).format(
            transcript=format_prompt_code_block(transcript_excerpt, language='transcript-with-timestamps'),
            segments=format_prompt_code_block(json.dumps(segments), language='json')
        )
    )
    return system_prompt, user_prompt


def _repair_index(value):
    """The segment index from a repair entry, or None. Accepts the digits a
    provider without enum enforcement may quote as a string."""
    # bool is a subclass of int in Python; exclude it explicitly so a stray
    # true/false in the index field cannot masquerade as 0/1.
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip('-').isdigit():
        return int(value.strip())
    return None


# Spelled-out forms of the vocabulary ("self-promotion" as often as "self_promo");
# a position word like "pre-roll" or a bare "ad" is still refused.
# Keys a category can arrive under: only Anthropic enforces the schema, so
# elsewhere fields are named freely.
_CATEGORY_KEY_HINTS = ('categor', 'segment_type', 'classification', 'type')


# Shared with sanitize_sponsor_label, which rejects a category name in the
# sponsor slot; one vocabulary, one normalizer.
_repair_category = repair_segment_category


def resolve_ad_category(ad: dict) -> str|None:
    """The segment category an ad object carries, wherever it put it.

    "category" first, then other keys a model uses for the same idea. The value
    is validated against the vocabulary either way, so a `type` of "ad" or
    "advertisement" contributes nothing while "self_promo" is taken at face value.
    """
    return _repair_category(_get_category(ad))

def _get_category(ad: dict) -> str|None:
    """The segment category an ad object carries, wherever it put it.

    "category" first, then the other keys a model uses for the same idea.
    """
    if not isinstance(ad, dict):
        return None
    category = ad.get('category')
    if category is not None:
        return str(category)
    for key, value in ad.items():
        kl = str(key).lower()
        if kl == 'category' or not any(h in kl for h in _CATEGORY_KEY_HINTS):
            continue
        # only use if it hints at a valid category
        value = str(value) if value is not None else None
        if value and _repair_category(value):
            return value
    return None


def parse_category_repair_response(response_text: str) -> dict[int, str]:
    """Parse the repair call's response into {index: category}.

    Accepts a bare JSON array of {"index", "category"} objects (json_object path)
    or {"categories": [...]} (tool-forced json_schema path, since tool input
    must be a JSON object). Returns {} on any parse failure or validation miss;
    callers treat that as nothing resolved and keep the sponsor default.
    """
    try:
        data = parse_jsonc(response_text)
    except (TypeError, ValueError):
        data_tuple = parse_jsonc_fuzzy_object_or_array(response_text)
        data = data_tuple[0] if data_tuple is not None else {}
    if isinstance(data, dict):
        data = data.get('categories')
    if not isinstance(data, list):
        return {}
    resolved = {}
    rejected = []
    for entry in data:
        if not isinstance(entry, dict):
            continue
        idx = _repair_index(entry.get('segment_id', entry.get('index')))
        category = _repair_category(entry.get('category'))
        if idx is None or category is None:
            rejected.append(entry)
            continue
        resolved[idx] = category
    if rejected:
        # Only Anthropic enforces the schema; every other provider can answer
        # in a shape this drops, and a silent drop reads as "the model had no
        # opinion". Say what came back so it is diagnosable.
        logger.info(
            "Category repair: ignored %d unusable entr%s, e.g. %s",
            len(rejected), 'y' if len(rejected) == 1 else 'ies',
            json.dumps(rejected[:3])[:200])
    return resolved
