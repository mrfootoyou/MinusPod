"""LLM response parsing helpers."""
import json
import logging
import re
from typing import Any, Callable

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
    > Note: This is significantly slower than `json.loads` or `parse_jsonc`, so try
    those first.

    It starts by searching from the given start position for the beginning of a
    JSON object ('{' ) or array ('['). It then attempts to parse it using
    `_parse_json_object` or `_parse_json_array`.
    Returns a tuple of the parsed value and the position immediately after it,
    or None if no parseable JSON object or array could be found.
    """
    if start >= len(text):
        return None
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
        return _parse_json_object_fuzzy(text, start)
    elif text[start] == '[':
        return _parse_json_array_fuzzy(text, start)
    else:
        return None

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

def _parse_json_token_fuzzy(text: str, start: int = 0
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

def _parse_json_string_fuzzy(text: str, start: int = 0) -> tuple[str, int] | None:
    """Parse a JSON-like string starting at the given position.
    - Allows standard JSON escape sequences like `\\n`, `\\t`, `\\r`, `\\b`,
      `\\f`, and `\\uXXXX`. Other escape sequences are treated as literals.
    - Unicode escape sequences can be 2 to 4 hex digits long (JSON requires 4).
    - Unescaped newline or end-of-text is an error (unterminated string).
    - Other unescaped control characters are allowed.
    - Two consecutive quotes inside the string are treated as a literal quote.

    Returns `None` if the string is unterminated.
    """
    tt = _parse_json_token_fuzzy(text, start)
    if tt is None or tt[0] != '"':
        return None
    i = tt[1]
    s = ''
    while i < len(text):
        ch = text[i]
        if ch == '\n':
            break  # unterminated string due to newline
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
    # reached end of text without closing quote.
    return None

def _parse_json_object_fuzzy(text: str, start: int = 0) -> tuple[dict, int] | None:
    """Parse a JSON object starting at the given position.
    Properties must parse cleanly to be included in the object.
    All non-essential commas are optional and skipped.
    Returns `None` if the closing brace is missing, or a property fails to parse.
    """
    tt = _parse_json_token_fuzzy(text, start)
    if tt is None or tt[0] != '{':
        return None
    i = tt[1]
    obj = {}
    while i < len(text):
        property = _parse_json_property_fuzzy(text, i)
        if property is not None:
            (name, value), i = property
            obj[name] = value  # may overwrite existing property
            continue  # successfully parsed a property, continue to next token
        # check next token...
        tt = _parse_json_token_fuzzy(text, i)
        if tt and tt[0] == '}':
            return obj, tt[1]  # closing brace found
        if tt and tt[0] == ',':
            i = tt[1]
            continue  # continue to next property
        break  # unexpected token
    # didn't find a closing brace
    return None

def _parse_json_property_fuzzy(text: str, start: int = 0
                              ) -> tuple[tuple[str, dict | list | str | int | float | bool | None], int] | None:
    """Parse a JSON property (name/value pair) starting at the given position."""
    name = _parse_json_string_fuzzy(text, start)
    if name is None:
        return None
    colon = _parse_json_token_fuzzy(text, name[1])
    if colon is None or colon[0] != ':':
        return None
    val = _parse_json_value_fuzzy(text, colon[1])
    if val is None:
        return None
    return (name[0], val[0]), val[1]

def _parse_json_array_fuzzy(text: str, start: int = 0) -> tuple[list, int] | None:
    """Parse a JSON array starting at the given position.
    All non-essential commas are optional and skipped.
    Returns `None` if the closing bracket is missing, or an item fails to parse.
    """
    tt = _parse_json_token_fuzzy(text, start)
    if tt is None or tt[0] != '[':
        return None
    i = tt[1]
    arr = []
    while i < len(text):
        value_tuple = _parse_json_value_fuzzy(text, i)
        if value_tuple is not None:
            value, i = value_tuple
            arr.append(value)
            continue  # successfully parsed a value, continue to next token
        # check next token...
        tt = _parse_json_token_fuzzy(text, i)
        if tt and tt[0] == ']':
            return arr, tt[1]  # closing bracket found
        if tt and tt[0] == ',':
            i = tt[1]  # continue to next value
            continue
        break  # unexpected token
    # didn't find a closing bracket
    return None

def _parse_json_value_fuzzy(text: str, start: int = 0
                           ) -> tuple[dict | list | str | int | float | bool | None, int] | None:
    """Parse a JSON value starting at the given position.
    > Note: This is significantly slower than `json.loads` or `parse_jsonc`, so try
    those first.
    """
    tt = _parse_json_token_fuzzy(text, start)
    if tt is None:
        return None
    tok, end = tt
    if not isinstance(tok, str):
        return tok, end  # primitive value token
    if tok == '{':
        return _parse_json_object_fuzzy(text, end - 1)
    if tok == '[':
        return _parse_json_array_fuzzy(text, end - 1)
    if tok == '"':
        return _parse_json_string_fuzzy(text, end - 1)
    return None  # not a value token


def json_object_is_blank(response_text: str | None) -> bool:
    """True when the body is a JSON object that names no answer at all.
    ``{}`` and ``{"ads": null}`` qualify; ``{"ads": []}`` does not, since an explicit
    empty list is the model answering "nothing here"."""
    response_text = response_text.strip() if response_text else ""
    if not response_text:
        return False
    try:
        parsed = parse_jsonc(response_text)
    except (json.JSONDecodeError, TypeError):
        return False
    if not isinstance(parsed, dict):
        return False
    return not parsed or all(v is None for v in parsed.values())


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


def _parse_json_response(response_text: str,
                         interpreter: Callable[[Any], tuple[dict|list, str] | None],
                         ) -> tuple[dict|list, str] | None:
    """Extract the response value from an LLM's json response.
    Returns (obj, extraction_method) or None if no valid json found.
    """
    # first attempt to parse a markdown code block containing json
    if '```' in response_text:
        code_block_match = re.search(r'```(?:json)?\r?\n(.*)\r?\n```',
                                     response_text, flags=re.DOTALL)
        if code_block_match:
            try:
                parsed = parse_jsonc(code_block_match.group(1))
                result = interpreter(parsed)
                if result is not None:
                    return result[0], "markdown_code_block"
            except (json.JSONDecodeError, TypeError):
                pass
        return None

    # strip any text before first json object/array and attempt direct parse
    cleaned_text = _strip_preamble(response_text)
    if not cleaned_text:
        return None
    try:
        parsed = parse_jsonc(cleaned_text)
        result = interpreter(parsed)
        if result is not None:
            return result
    except (json.JSONDecodeError, TypeError):
        pass

    # try fuzzy parsing (ignores minor JSON malformations)
    fuzzy_result = parse_jsonc_fuzzy_object_or_array(cleaned_text)
    if fuzzy_result is not None:
        parsed, _ = fuzzy_result
        result = interpreter(parsed)
        if result is not None:
            return result[0], "bracket_fallback"  # indicates fuzzy parsing

    # output is either truncated or malformed JSON. Reject it to avoid partial results.
    return None


_AD_KEY_CANDIDATES = ('ads', 'segments',
                      'ad', 'segment',
                      'ads_detected', 'advertisement_segments',
                      'ads_and_sponsorships', 'ad_segments')

def _contains_start_and_end(p: dict) -> bool:
    """Check if a dictionary has both start and end markers."""
    has_start = 'start' in p or any(k in p for k in ('start_id', 'start_time', 
                                                     'start_seconds', 'startid', 
                                                     'start_segment_id', 'ad_start'))
    if not has_start:
        return False
    return 'end' in p or any(k in p for k in ('end_id', 'end_time', 
                                              'end_seconds', 'endid', 
                                              'end_segment_id', 'ad_end'))

def _filter_valid_ads(parsed: list) -> list:
    """Filter out entries that do not have both start and end markers."""
    return [p for p in parsed if isinstance(p, dict) and _contains_start_and_end(p)]

def _extract_ads_from_parsed(parsed) -> tuple[list[dict], str] | None:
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
    res = _parse_json_response(response_text, _extract_ads_from_parsed)
    if res is None:
        if slug:
            logger.warning("[%s:%s] Failed to parse json response:\n%s", slug, episode_id, response_text)
        return None, None
    value, method = res
    if slug:
        logger.debug("[%s:%s] Parsed json response (%s)", slug, episode_id, method)
    return value, method  # type:ignore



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
    res = _parse_json_response(response_text, _first_dict)
    if res is None:
        if slug:
            logger.warning("[%s:%s] Failed to parse json response:\n%s", slug, episode_id, response_text)
        return None, None
    value, method = res
    if slug:
        logger.debug("[%s:%s] Parsed json response (%s)", slug, episode_id, method)
    return value, method  # type:ignore
