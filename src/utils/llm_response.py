"""LLM response parsing helpers."""
import json
import logging
import re

logger = logging.getLogger(__name__)

def parse_jsonc(json_str: str):
    """Wrapper around `json.loads()` which handles comments and trailing commas."""
    # Match double-quoted strings OR comments (//... or /*...*/) OR trailing commas
    pattern = r'("(?:\\.|[^"\\])*")|//[^\r\n]*|/\*[\s\S]*?\*/|,(?=\s*[}\]])'
    # Preserve double-quoted strings, remove comments and trailing commas
    cleaned = re.sub(pattern, lambda m: m.group(1) or "", json_str)
    return json.loads(cleaned)

def parse_jsonc_fuzzy_object_or_array(text: str, start: int = 0
                                      ) -> tuple[dict | list, int] | None:
    """Attempt to extract a single JSON object or array starting at a given
    position using lenient parsing strategies.
    It starts by searching from the given start position for the beginning of a
    JSON object ('{' ) or array ('['). It then attempts to parse it using the
    appropriate parsing function. If parsing fails, it continues searching for
    the next potential JSON object or array. If the found JSON object or array
    is valid but incomplete, it returns what could be successfully parsed.
    Returns a tuple of the parsed value and the position immediately after it,
    or None if no parseable JSON object or array could be found.
    """
    while start < len(text):
        obj_start = text.find('{', start)
        arr_start = text.find('[', start, obj_start if obj_start != -1 else None)
        if obj_start == -1:
            start = arr_start
        elif arr_start == -1:
            start = obj_start
        else:
            start = min(obj_start, arr_start)
        if start == -1:
            return None
        if text[start] == '{':
            value_tuple = _parse_json_object(text, start)
        elif text[start] == '[':
            value_tuple = _parse_json_array(text, start)
        else:
            value_tuple = None
        if value_tuple is not None:
            return value_tuple
        start += 1 # continue searching

def _parse_json_comment(text: str, start: int = 0) -> tuple[str, int] | None:
    """Parse a JSON comment (`//` or `/* */`) starting at the given position."""
    if text.startswith('//', start):
        end = text.find('\n', start + 1)
        if end == -1:
            end = len(text)
        return text[start:end], end
    if text.startswith('/*', start):
        end = text.find('*/', start + 2)
        if end == -1:
            return text[start:], len(text)
        return text[start:end+2], end + 2
    return None

def _skip_json_whitespace(text: str, start: int = 0) -> int:
    """Skip over whitespace and comments (both `//` and `/* */`) starting at
    the given position.
    Skips any whitespace character whereas JSON only allows ` `, `\\t`, `\\r`, and `\\n`.
    """
    while True:
        while start < len(text) and text[start].isspace():
            start += 1
        comment = _parse_json_comment(text, start)
        if comment is None:
            return start  # no more whitespace or comments
        start = comment[1]

def _parse_json_token(text: str, start: int = 0
                      ) -> tuple[str | float | int | bool | None, int] | None:
    """Parse a JSON token, case-insensitively, starting at the given position.
    Whitespace and comments are skipped before parsing the token.
    Primitive values (numbers, booleans, null) are returned as their
    corresponding Python types.
    String values only return the opening quote token.
    Returns a tuple of the parsed value and the position after the token, or
    None if no valid token is found.
    """
    start = _skip_json_whitespace(text, start)
    if start >= len(text):
        return None
    if text[start] in '",:{}[]':
        return text[start], start + 1
    if text.startswith('-', start) or text[start].isdigit():
        p = re.compile(r'-?\d+(\.\d+)?([eE][+-]?\d+)?')
        match = p.match(text, start)
        if match:
            try:
                if match.group(1) or match.group(2):
                    return float(match.group()), match.end()
                return int(match.group()), match.end()
            except ValueError:
                return None  # invalid number (too large?)
    # check for case-insensitive null, true, false tokens
    test = text[start:start+5].lower()
    if test.startswith('null'): return None, start + 4
    if test.startswith('true'): return True, start + 4
    if test.startswith('false'): return False, start + 5
    return None

_JSON_ESCAPE_SEQUENCES = {
    'n': '\n',
    't': '\t',
    'r': '\r',
    'b': '\b',
    'f': '\f',
}

def _parse_json_string(text: str, start: int = 0) -> tuple[str, int] | None:
    """Parse a JSON-like string starting at the given position.
    Allows for unterminated strings at end-of-line or end-of-text.
    Allows standard JSON escape sequences like `\\n`, `\\t`, `\\r`, `\\b`,
    `\\f`, and `\\uXXXX`. Other escape sequences are treated as literals.
    Unicode escape sequences can be 2 to 4 hex digits long (JSON requires 4).
    Unescaped newlines (`\\r` or `\\n`) are treated as end-of-string markers.
    Other unescaped control characters are allowed.
    Two consecutive quotes inside the string are treated as a literal quote.
    """
    tt = _parse_json_token(text, start)
    if tt is None or tt[0] != '"':
        return None
    i = tt[1]
    s = ''
    while i < len(text):
        ch = text[i]
        if ch == '\r' or ch == '\n':
            return s, i  # unterminated string due to newline
        if ch == '"':
            # treat two consecutive double quotes as a literal quote
            if i + 1 < len(text) and text[i + 1] == '"':
                s += '"'
                i += 2
                continue
            return s, i + 1  # closing quote found
        if ch == '\\' and i + 1 < len(text):
            i += 1
            ch = text[i]
            if ch in _JSON_ESCAPE_SEQUENCES:
                s += _JSON_ESCAPE_SEQUENCES[ch]
            elif ch == 'u':
                length = 0
                while length < 4 and i+1+length < len(text) and text[i+1+length] in '0123456789abcdefABCDEF':
                    length += 1
                if length >= 2:
                    s += chr(int(text[i+1:i+1+length], 16))
                    i += length
                else:
                    s += ch  # treat as literal 'u'
            else:
                s += ch  # literal backslash sequence
        else:
            s += ch
        i += 1
    # reached end of text without closing quote. Return the string parsed so far.
    return s, i

def _parse_json_object(text: str, start: int = 0) -> tuple[dict, int] | None:
    """Parse a JSON object starting at the given position.
    Properties must parse cleanly to be included in the object.
    If the closing brace is missing, or a property fails to parse, the object
    parsed so far is returned.
    All commas are skipped.
    """
    tt = _parse_json_token(text, start)
    if tt is None or tt[0] != '{':
        return None
    i = tt[1]
    obj = {}
    while i < len(text):
        property = _parse_json_property(text, i)
        if property is not None:
            (name, value), i = property
            obj[name] = value  # may overwrite existing property
            continue  # successfully parsed a property, continue to next token
        # check next token...
        tt = _parse_json_token(text, i)
        if tt and tt[0] == '}':
            return obj, tt[1]  # closing brace found
        if tt and tt[0] == ',':
            i = tt[1]
            continue  # continue to next property
        break  # unexpected token
    # didn't find a closing brace, return what we have so far
    return obj, i

def _parse_json_property(text: str, start: int = 0
                         ) -> tuple[tuple[str, dict | list | str | int | float | bool | None], int] | None:
    """Parse a JSON property (name/value pair) starting at the given position."""
    name = _parse_json_string(text, start)
    if name is None:
        return None
    colon = _parse_json_token(text, name[1])
    if colon is None or colon[0] != ':':
        return None
    val = _parse_json_value(text, colon[1])
    if val is None:
        return None
    return (name[0], val[0]), val[1]

def _parse_json_array(text: str, start: int = 0) -> tuple[list, int] | None:
    """Parse a JSON array starting at the given position.
    If the closing bracket is missing, or an item fails to parse, the array
    parsed so far is returned.
    All commas are skipped.
    """
    tt = _parse_json_token(text, start)
    if tt is None or tt[0] != '[':
        return None
    i = tt[1]
    arr = []
    while i < len(text):
        value_tuple = _parse_json_value(text, i)
        if value_tuple is not None:
            value, i = value_tuple
            arr.append(value)
            continue  # successfully parsed a value, continue to next token
        # check next token...
        tt = _parse_json_token(text, i)
        if tt and tt[0] == ']':
            return arr, tt[1]  # closing bracket found
        if tt and tt[0] == ',':
            i = tt[1]  # continue to next value
            continue
        break  # unexpected token
    # didn't find a closing bracket, return what we have so far
    return arr, i

def _parse_json_value(text: str, start: int = 0
                      ) -> tuple[dict | list | str | int | float | bool | None, int] | None:
    """Parse a JSON value starting at the given position."""
    tt = _parse_json_token(text, start)
    if tt is None:
        return None
    tok, end = tt
    if not isinstance(tok, str):
        return tok, end  # primitive value token
    if tok == '{':
        return _parse_json_object(text, end - 1)
    if tok == '[':
        return _parse_json_array(text, end - 1)
    if tok == '"':
        return _parse_json_string(text, end - 1)
    return None  # not a value token


def json_object_is_blank(response_text: str | None) -> bool:
    """True when the body is a JSON object that names no answer at all.
    ``{}`` and ``{"ads": null}`` qualify; ``{"ads": []}`` does not, since an explicit
    empty list is the model answering "nothing here"."""
    try:
        parsed = parse_jsonc((response_text or "").strip())
    except (json.JSONDecodeError, TypeError):
        return False
    if not isinstance(parsed, dict):
        return False
    return not parsed or all(v is None for v in parsed.values())


def find_json_array_candidates(text: str):
    """Yield each top-level ``[...]`` substring of ``text``, left to right.

    Single-pass scan tracking bracket depth and string context (brackets inside
    ``"..."`` and comments (``//...`` or ``/*...*/``) are ignored).
    """
    depth = 0
    start = -1
    in_comment = ''
    in_string = False
    escape = False
    for i, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == '\\':
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if in_comment:
            if in_comment == '/' and ch == '\n':
                in_comment = ''  # end of single-line comment
            elif in_comment == '*' and ch == '/' and text[i-1] == '*':
                in_comment = ''  # end of multi-line comment
            continue
        if (ch == '/' or ch == '*') and i > 0 and text[i-1] == '/':
            in_comment = ch
            continue
        if ch == '"':
            in_string = True
            continue
        if ch == '[':
            if depth == 0:
                start = i
            depth += 1
        elif ch == ']':
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    yield text[start:i + 1]
                    start = -1


def _strip_preamble(text: str) -> str:
    """Strip any leading text before the first JSON object or array in the input text."""
    obj_start = text.find('{')
    arr_start = text.find('[', 0, obj_start if obj_start >= 0 else None)
    if obj_start == -1 and arr_start == -1:
        return "" # no JSON object or array found
    if obj_start == -1:
        return text[arr_start:]
    if arr_start == -1:
        return text[obj_start:]
    return text[min(obj_start, arr_start):]


_NON_AD_TYPES = {'content', 'show', 'music', 'intro', 'outro'}


def _segment_entries_to_ads(entries):
    """Segments-wrapped responses: an entry with start/end is an ad unless an
    explicit type marks it non-ad (models rarely emit type at all, #631)."""
    ads = []
    for s in entries:
        if not isinstance(s, dict) or 'start' not in s or 'end' not in s:
            continue
        t = str(s.get('type', '')).lower()
        if t and t != 'advertisement' and t in _NON_AD_TYPES:
            continue
        ads.append(s)
    return ads

_AD_KEY_CANDIDATES = ('ads', 'segments',
                      'ad', 'segment',
                      'ads_detected', 'advertisement_segments',
                      'ads_and_sponsorships', 'ad_segments')

def _contains_start_and_end(p: dict) -> bool:
    """Check if a dictionary has both start and end markers."""
    has_start = 'start' in p or any(k in p for k in (f'start_id', f'start_time', 
                                                     f'start_seconds', f'startid', 
                                                     f'start_segment_id', 'ad_start'))
    if not has_start:
        return False
    return 'end' in p or any(k in p for k in (f'end_id', f'end_time', 
                                              f'end_seconds', f'endid', 
                                              f'end_segment_id', 'ad_end'))

def _filter_valid_ads(parsed: list) -> list:
    """Filter out entries that do not have both start and end markers."""
    return [p for p in parsed if isinstance(p, dict) and _contains_start_and_end(p)]

def _extract_ads_from_parsed(parsed) -> tuple[list | None, str] | None:
    """Extract ads from a parsed JSON structure, returning a tuple of ``(ads_list,
    extraction_method)`` or None, where ``ads_list`` is a list of ad entries containing
    both start and end markers."""
    if isinstance(parsed, list):
        return _filter_valid_ads(parsed), "json_array_direct"
    if isinstance(parsed, dict):
        for key in _AD_KEY_CANDIDATES:
            if key in parsed and isinstance(parsed[key], list):
                return _filter_valid_ads(parsed[key]), f"json_object_{key}_key"
        parsed = _filter_valid_ads([parsed])
        return parsed, ("json_object_single_ad" if parsed else "json_object_no_ads")
    return None


def extract_json_ads_array(
    response_text: str,
    slug: str | None = None,
    episode_id: str | None = None,
) -> tuple[list | None, str | None]:
    """Extract a JSON array of ad dicts from an LLM's response text.

    Strategies in order: direct parse (incl. wrapper objects), markdown code block,
    bracket-depth scan, first '[' to last ']'.

    Returns (ads_list, extraction_method) or (None, None) if no valid JSON found.
    """
    code_block_match = re.search(r'```(?:json)?\r?\n(.*)\r?\n```', response_text, flags=re.DOTALL) if '```' in response_text else None
    if code_block_match:
        try:
            parsed = parse_jsonc(code_block_match.group(1))
            result = _extract_ads_from_parsed(parsed)
            if result is not None:
                return result[0], "markdown_code_block"
        except json.JSONDecodeError:
            pass

    cleaned_text = _strip_preamble(response_text)
    if not cleaned_text:
        return None, None
    try:
        parsed = parse_jsonc(cleaned_text)
        result = _extract_ads_from_parsed(parsed)
        if result is not None:
            return result
    except json.JSONDecodeError:
        pass

    # Output is either truncated or malformed JSON, try fuzzy parsing
    parsed = None
    start = 0
    while start < len(response_text):
        data_tuple = parse_jsonc_fuzzy_object_or_array(response_text, start)
        if data_tuple is None:
            break
        fuzzy, end = data_tuple
        if parsed is None:
            if isinstance(fuzzy, dict):
                # this may be the top-level response. look for an ads list
                for key in _AD_KEY_CANDIDATES:
                    if key in fuzzy and isinstance(fuzzy[key], list):
                        fuzzy = fuzzy[key]
                        break
            if isinstance(fuzzy, dict):
                parsed = { "ads": [fuzzy] }
            elif isinstance(fuzzy, list):
                parsed = { "ads": fuzzy }
            # else ignore
        else:
            # append subsequent objects to the "ads" list
            if isinstance(fuzzy, dict):
                parsed["ads"].append(fuzzy)
            elif isinstance(fuzzy, list):
                parsed["ads"].extend(p for p in fuzzy if isinstance(p, dict))
            # else ignore
        start = end  # try for more
    if parsed is not None:
        result = _extract_ads_from_parsed(parsed)
        if result is not None:
            return result[0], "fuzzy_json_parser"

    return None, None


_TRUNC_NUMERIC_RE = re.compile(r'"(\w+)"\s*:\s*(-?\d+(?:\.\d+)?)')
_TRUNC_STRING_RE = re.compile(r'"(\w+)"\s*:\s*"([^"]{0,500})')


def _salvage_truncated_single_ad(response_text: str) -> dict | None:
    """Recover an ad dict from a single-ad JSON object truncated by ``max_tokens``.

    Verbose ``reason`` fields can hit the limit before the closing brace, so the
    upstream strategies all fail. Regex-extracts the numeric fields and any partial
    reason; returns the dict only if both ``start`` and ``end`` were recovered,
    since IoU matching needs them and no-ad beats a fabricated row.
    """
    text = response_text.lstrip()
    # Reviewer + detector prompts return an array of ad verdicts; truncation
    # lands inside the first object. Strip the array wrapper so the salvage
    # regex passes can recover start/end/reason from the partial body.
    if text.startswith("["):
        text = text[1:].lstrip()
    if not text.startswith("{"):
        return None
    fields: dict = {}
    for m in _TRUNC_NUMERIC_RE.finditer(text):
        key, raw = m.group(1), m.group(2)
        if key in ("start", "end", "confidence", "start_time", "end_time",
                  "start_seconds", "end_seconds"):
            try:
                fields[key] = float(raw)
            except ValueError:
                continue
    for m in _TRUNC_STRING_RE.finditer(text):
        key, val = m.group(1), m.group(2)
        if key in ("reason", "sponsor", "advertiser", "end_text", "description"):
            fields.setdefault(key, val)
    start_ok = "start" in fields or "start_time" in fields or "start_seconds" in fields
    end_ok = "end" in fields or "end_time" in fields or "end_seconds" in fields
    if start_ok and end_ok:
        return fields
    return None


def find_first_dict_with_key(obj, key: str) -> dict | None:
    """Return the first dict in a parsed JSON value with ``key`` at its top level.

    Recovers verdicts that the LLM wrapped in metadata or nested in an array.
    """
    if isinstance(obj, dict):
        if key in obj:
            return obj
        for value in obj.values():
            found = find_first_dict_with_key(value, key)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = find_first_dict_with_key(item, key)
            if found is not None:
                return found
    return None


def _first_dict(parsed) -> tuple[dict, str] | None:
    """Parse the response text and return the first dict with the given key."""
    if isinstance(parsed, dict):
        return parsed, "json_object_direct"
    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        return parsed[0], "json_array_first_object"
    return None

def extract_json_object(
    response_text: str,
    slug: str | None = None,
    episode_id: str | None = None,
) -> tuple[dict | None, str | None]:
    """Extract a single JSON object from an LLM's response text.

    For callers (e.g. the ad reviewer) expecting one object per call. Strategies in
    order: direct parse, markdown code block, first '{' to last '}'.

    Returns (obj, extraction_method) or (None, None) if no valid JSON found.
    """
    code_block_match = re.search(r'```(?:json)?\r?\n(.*)\r?\n```', response_text, flags=re.DOTALL) if '```' in response_text else None
    if code_block_match:
        try:
            parsed = parse_jsonc(code_block_match.group(1))
            result = _first_dict(parsed)
            if result is not None:
                return result[0], "markdown_code_block"
        except json.JSONDecodeError:
            pass

    cleaned_text = _strip_preamble(response_text)
    if not cleaned_text:
        return None, None
    try:
        parsed = parse_jsonc(cleaned_text)
        result = _first_dict(parsed)
        if result is not None:
            return result
    except json.JSONDecodeError:
        pass

    # Output is either truncated or malformed JSON, try fuzzy parsing
    fuzzy_result = parse_jsonc_fuzzy_object_or_array(response_text)
    if fuzzy_result is not None:
        parsed, _ = fuzzy_result
        result = _first_dict(parsed)
        if result is not None:
            return result[0], "fuzzy_json_parser"

    return None, None
