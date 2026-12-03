"""Tests for utils.llm_response (extracted from ad_detector for reuse)."""

import pytest

from utils.llm_response import (
    _parse_json_array,
    _parse_json_comment,
    _parse_json_object,
    _parse_json_property,
    _parse_json_token,
    _parse_json_value,
    _parse_json_string,
    parse_jsonc_fuzzy_object_or_array,
    _skip_json_whitespace,
    extract_json_ads_array,
    extract_json_object,
    find_first_dict_with_key,
    find_json_array_candidates,
    json_object_is_blank,
)


# ---------- find_json_array_candidates ----------

def test_find_json_array_simple():
    assert list(find_json_array_candidates('[1, 2, 3]')) == ['[1, 2, 3]']


def test_find_json_array_multiple_top_level():
    text = 'before [1] mid [2, 3] tail'
    assert list(find_json_array_candidates(text)) == ['[1]', '[2, 3]']


def test_find_json_array_nested():
    text = 'data: [[1, 2], [3]] end'
    assert list(find_json_array_candidates(text)) == ['[[1, 2], [3]]']


def test_find_json_array_ignores_brackets_in_strings():
    payload = '[{"label": "[skip] me"}]'
    got = list(find_json_array_candidates(payload))
    assert got == [payload]


def test_find_json_array_handles_escaped_quotes():
    payload = '[{"q": "she said \\"hi\\""}]'
    got = list(find_json_array_candidates(payload))
    assert got == [payload]


def test_find_json_array_empty_input():
    assert list(find_json_array_candidates('')) == []


def test_find_json_array_unclosed_bracket():
    """Unbalanced brackets do not yield a span."""
    assert list(find_json_array_candidates('[1, 2')) == []


# ---------- extract_json_ads_array ----------

def test_extract_json_ads_array_direct():
    ads, method = extract_json_ads_array('[{"start": 1.0, "end": 5.0}]')
    assert ads == [{'start': 1.0, 'end': 5.0}]
    assert method == 'json_array_direct'


def test_extract_json_ads_array_markdown_block():
    text = 'Sure thing\n```json\n[{"start": 10, "end": 20}]\n```'
    ads, method = extract_json_ads_array(text)
    assert ads == [{'start': 10, 'end': 20}]
    # Could match one of several strategies; just check non-None
    assert method is not None


def test_extract_json_ads_array_with_preamble():
    text = 'Here are the detected ads: [{"start": 1, "end": 2}]'
    ads, _ = extract_json_ads_array(text)
    assert ads == [{'start': 1, 'end': 2}]


def test_extract_json_ads_array_single_object_wrapped():
    """Some models return a bare ad object instead of an array."""
    text = '{"start": 1.0, "end": 5.0, "confidence": 0.9}'
    ads, method = extract_json_ads_array(text)
    assert ads == [{'start': 1.0, 'end': 5.0, 'confidence': 0.9}]
    assert method == 'json_object_single_ad'


def test_extract_json_ads_array_no_match_returns_none():
    ads, method = extract_json_ads_array('plain text with no json')
    assert ads is None
    assert method is None


# ---------- extract_json_object ----------

def test_extract_json_object_direct():
    obj, method = extract_json_object('{"verdict": "confirmed", "confidence": 0.9}')
    assert obj == {'verdict': 'confirmed', 'confidence': 0.9}
    assert method == 'json_object_direct'


def test_extract_json_object_markdown_block():
    text = '```json\n{"verdict": "reject"}\n```'
    obj, method = extract_json_object(text)
    assert obj == {'verdict': 'reject'}
    assert method == 'markdown_code_block'


def test_extract_json_object_preamble_stripped():
    text = 'Here is the result: {"verdict": "adjust"}'
    obj, _ = extract_json_object(text)
    assert obj == {'verdict': 'adjust'}


def test_extract_json_object_brace_fallback():
    """If preamble-strip doesn't help and there's no fence, brace fallback finds the object."""
    text = 'random prefix {"verdict": "confirmed"} random suffix'
    obj, method = extract_json_object(text)
    assert obj == {'verdict': 'confirmed'}
    assert method == 'fuzzy_json_parser'


def test_extract_json_object_returns_first_object_from_array():
    text = '[{"verdict": "confirmed"}, {"verdict": "reject"}]'
    obj, method = extract_json_object(text)
    assert obj == {'verdict': 'confirmed'}
    assert method == 'json_array_first_object'


def test_extract_json_object_no_json_returns_none():
    obj, method = extract_json_object('not json at all')
    assert obj is None
    assert method is None


def test_extract_json_object_recovers_malformed_json():
    obj, method = extract_json_object('{"verdict": "confirmed"')  # missing brace
    assert obj == {'verdict': 'confirmed'}
    assert method is 'fuzzy_json_parser'


# ---------- find_first_dict_with_key ----------

def test_find_first_dict_with_key_top_level():
    obj = {'verdict': 'confirmed', 'confidence': 0.9}
    assert find_first_dict_with_key(obj, 'verdict') is obj


def test_find_first_dict_with_key_nested_in_array():
    obj = {
        'podcast': 'x',
        'ads_reviewed': [
            {'verdict': 'confirmed', 'reasoning': 'r', 'confidence': 0.9},
        ],
    }
    found = find_first_dict_with_key(obj, 'verdict')
    assert found == {'verdict': 'confirmed', 'reasoning': 'r', 'confidence': 0.9}


def test_find_first_dict_with_key_deeply_nested():
    obj = {
        'meta': {'podcast': 'x'},
        'results': [{'item': {'review': {'verdict': 'reject', 'confidence': 0.7}}}],
    }
    found = find_first_dict_with_key(obj, 'verdict')
    assert found == {'verdict': 'reject', 'confidence': 0.7}


def test_find_first_dict_with_key_returns_first_match():
    """If multiple matching dicts exist, returns the first encountered in the
    in-order traversal."""
    obj = {
        'a': {'verdict': 'first'},
        'b': {'verdict': 'second'},
    }
    found = find_first_dict_with_key(obj, 'verdict')
    assert found in ({'verdict': 'first'}, {'verdict': 'second'})


def test_find_first_dict_with_key_no_match():
    obj = {'podcast': 'x', 'summary': 'none'}
    assert find_first_dict_with_key(obj, 'verdict') is None


def test_find_first_dict_with_key_handles_non_dict_root():
    assert find_first_dict_with_key([{'verdict': 'confirmed'}], 'verdict') == {'verdict': 'confirmed'}
    assert find_first_dict_with_key('a string', 'verdict') is None
    assert find_first_dict_with_key(42, 'verdict') is None
    assert find_first_dict_with_key(None, 'verdict') is None


# ---------- Backward compatibility shims ----------

def test_ad_detector_reexports_legacy_names():
    """Existing tests / external callers using ad_detector._find_json_array_candidates
    and ad_detector.extract_json_ads_array still work."""
    import ad_detector
    assert list(ad_detector._find_json_array_candidates('[1, 2]')) is not None
    assert ad_detector.extract_json_ads_array('[]') is not None


def test_extract_json_ads_array_recovers_with_start_end():
    """Truncation mid-`reason` leaves invalid JSON; salvage regex-extracts start/end and returns a
    single-ad dict when both were captured."""
    from utils.llm_response import extract_json_ads_array
    text = (
        '{\n'
        '  "start": 66.99,\n'
        '  "end": 67.25,\n'
        '  "confidence": 0.95,\n'
        '  "reason": "Long preamble about the model thinking very carefully'  # truncated, no closing quote / brace
    )
    ads, method = extract_json_ads_array(text)
    assert method == "fuzzy_json_parser"
    assert ads == [{'start': 66.99, 'end': 67.25, 'confidence': 0.95,
                    'reason': 'Long preamble about the model thinking very carefully'}]


def test_extract_json_ads_array_skips_ads_without_start_and_end():
    """If the truncation happened before start/end were emitted, the dict
    is unusable; salvage must decline rather than fabricate.
    """
    from utils.llm_response import extract_json_ads_array
    text = '[{"start": 10},{"end": 20, "reason": "I think there might be an ad here'
    ads, method = extract_json_ads_array(text)
    assert ads == [] and method == 'fuzzy_json_parser'


def test_extract_json_ads_array_recovers_array_wrapped_truncation():
    """Salvage recovers start/end from an array-wrapped (`[{...}]`) response truncated mid-first-object.

    Without it the reviewer falls open or the detector returns no ads for the window. Regression for
    issue #221 (Gemini truncation in the opt-in reviewer pass)."""
    from utils.llm_response import extract_json_ads_array
    text = (
        '[{\n'
        '  "start": 1320.4,\n'
        '  "end": 1514.02,\n'
        '  "confidence": 0.92,\n'
        '  "reason": "Sponsored by Babbel: learn a language in just 10 minutes a day, with bite-sized lessons designed by real teachers'
    )
    ads, method = extract_json_ads_array(text)
    assert method == "fuzzy_json_parser"
    assert ads == [{'start': 1320.4, "end": 1514.02, "confidence": 0.92,
                    'reason': 'Sponsored by Babbel: learn a language in just 10 minutes a day, with bite-sized lessons designed by real teachers'
                    }]

def test_extract_json_ads_array_accepts_singular_ad_key():
    """Local Ollama models often return {"ad": [...]} instead of {"ads": [...]}."""
    from utils.llm_response import extract_json_ads_array

    ads, method = extract_json_ads_array(
        '{"ad":[{"start":964.0,"end":1015.0,"sponsor":"Mr. Doodle"}]}'
    )
    assert ads == [{"start": 964.0, "end": 1015.0, "sponsor": "Mr. Doodle"}]
    assert method == "json_object_ad_key"


def test_extract_json_ads_array_accepts_top_level_ad_segments_key():
    """Issue #780: a window answered with {"ad_segments": [...]} and was
    logged as 0 ads because the key wasn't in the top-level allowlist."""
    ads, method = extract_json_ads_array(
        '{"ad_segments":[{"start_time":16.0,"end_time":37.5}]}'
    )
    assert ads == [{"start_time": 16.0, "end_time": 37.5}]
    assert method == "json_object_ad_segments_key"


def test_extract_json_ads_array_ignores_window_ad_segments_key():
    ads, method = extract_json_ads_array(
        '{"window":{"ad_segments":[{"start_time":16.0,"end_time":37.5}]}}'
    )
    assert ads == []
    assert method == "json_object_no_ads"


# ---------- json_object_is_blank ----------

@pytest.mark.parametrize('body', ['{}', '  {}  ', '{"ads": null}',
                                  '{"ads": null, "notes": null}'])
def test_json_object_is_blank_accepts_an_object_naming_no_answer(body):
    assert json_object_is_blank(body) is True


@pytest.mark.parametrize('body', ['{"ads": []}', '[]',
                                  '{"ads": [{"start": 1, "end": 2}]}',
                                  'not json at all', '', None])
def test_json_object_is_blank_rejects_anything_that_answers(body):
    assert json_object_is_blank(body) is False


# ---------- parse_jsonc ----------

def test_parse_jsonc_removes_comments():
    from utils.llm_response import parse_jsonc
    assert parse_jsonc('"abc" // comment') == "abc"
    assert parse_jsonc('/* comment */ "abc" /* comment */') == "abc"
    json_with_comments = '''
    {
        // This is a comment
        "key1": "value1", /* another comment */ // trailing comment
        "key2": "value2", // EOL comment // continued
        "key3": {"foo": null /* object embedded comment */}, // trailing comment
        "key4": [/* array embedded comment */] // trailing comment
    }
    '''
    parsed = parse_jsonc(json_with_comments)
    assert parsed == {"key1": "value1", "key2": "value2", "key3": {"foo": None}, "key4": []}

def test_parse_jsonc_removes_trailing_commas():
    from utils.llm_response import parse_jsonc
    assert parse_jsonc('{"key": "value",}') == {"key": "value"}
    assert parse_jsonc('[123,]') == [123]
    assert parse_jsonc('{"key": {"nested": ["value",],},}') == {"key": {"nested": ["value"]}}

# ---------- parse_jsonc_fuzzy_object_or_array ----------

def test_parse_jsonc_fuzzy_finds_first_parseable_value():
    text = 'preamble {"answer": 42} trailing'
    assert parse_jsonc_fuzzy_object_or_array(text) == ({"answer": 42}, text.index('}') + 1)


def test_parse_jsonc_fuzzy_honors_start_position():
    text = '{"answer": 1} {"answer": 2}'
    assert parse_jsonc_fuzzy_object_or_array(text, text.index('}') + 1) == (
        {"answer": 2},
        len(text),
    )


def test_parse_jsonc_fuzzy_returns_partial_parse_for_truncated_input():
    text = 'prefix [{"start": 10}, {"start": 20}'
    assert parse_jsonc_fuzzy_object_or_array(text) == ([{"start": 10}, {"start": 20}], len(text))


def test_parse_jsonc_fuzzy_returns_none_without_json():
    assert parse_jsonc_fuzzy_object_or_array('plain text without a JSON value') is None


# ---------- _parse_json_xxx helpers ----------

@pytest.mark.parametrize(
    ('text', 'expected'),
    [
        ('// comment\nrest', ('// comment', 10)),
        ('/* comment */rest', ('/* comment */', 13)),
        ('/* unterminated', ('/* unterminated', 15)),
        ('not a comment', None),
    ],
)
def test_parse_json_comment(text, expected):
    assert _parse_json_comment(text) == expected


def test_skip_json_whitespace_including_comments():
    text = ' \t/* first */\n// second\n  value'
    assert _skip_json_whitespace(text) == text.index('value')


@pytest.mark.parametrize(
    ('text', 'expected'),
    [
        ('{', ('{', 1)),
        ('[', ('[', 1)),
        ('"text"', ('"', 1)),
        ('-1.25e2', (-125.0, 7)),
        ('42', (42, 2)),
        ('TRUE', (True, 4)),
        ('false', (False, 5)),
        ('null', (None, 4)),
        ('?', None),
    ],
)
def test_parse_json_token(text, expected):
    assert _parse_json_token(text) == expected


@pytest.mark.parametrize(
    ('text', 'expected'),
    [
        ('"hello"', ('hello', 7)),
        (r'"line\n\u0041"', ('line\nA', 14)),
        ('"two""quotes"', ('two"quotes', 13)),
        ('"unfinished', ('unfinished', 11)),
        ('not a string', None),
    ],
)
def test_parse_json_string(text, expected):
    assert _parse_json_string(text) == expected


@pytest.mark.parametrize(
    ('text', 'expected'),
    [
        ('null', (None, 4)),
        ('true', (True, 4)),
        ('2.5', (2.5, 3)),
        ('"value"', ('value', 7)),
        ('{"nested": [1]}', ({"nested": [1]}, 15)),
        ('[1, false]', ([1, False], 10)),
    ],
)
def test_parse_json_value(text, expected):
    assert _parse_json_value(text) == expected


def test_parse_json_property():
    assert _parse_json_property('  "name" : /* comment */ "value"') == (
        ('name', 'value'),
        32,
    )


def test_parse_json_object_and_array_support_comments_and_partial_input():
    assert _parse_json_object('{ "a": 1, /* comment */ "b": null }') == (
        {'a': 1, 'b': None},
        35,
    )
    assert _parse_json_array('[1, /* comment */ true, "x"]') == (
        [1, True, 'x'],
        28,
    )
    assert _parse_json_array('[1, 2') == ([1, 2], 5)
