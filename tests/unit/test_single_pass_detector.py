"""Unit and pipeline tests for the Single-pass (Lite) ad detector."""
from contextlib import ExitStack
from types import SimpleNamespace
import json
import os
import sys
import tempfile
from unittest.mock import MagicMock, patch

os.environ.setdefault('MINUSPOD_DATA_DIR', tempfile.mkdtemp(prefix='single_pass_test_'))
os.environ.setdefault('SECRET_KEY', 'test-secret')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

import pytest  # noqa: E402

import single_pass_detector  # noqa: E402
from config import (  # noqa: E402
    DETECTION_MODE_SINGLE_PASS,
    ModelNotConfiguredError,
    SEGMENT_CATEGORIES,
)
from llm_client import ProviderRateLimitedError  # noqa: E402
import main_app.processing as processing  # noqa: E402
from main_app.pipeline import cuts, detect, keep_rules, signals  # noqa: E402
from tests.unit.pipeline_run_support import _row, _run_pipeline  # noqa: E402


def _make_ctx():
    return SimpleNamespace(
        slug='tech-pod',
        episode_id='ep-123',
        podcast_name='Tech Pod',
        episode_title='Episode 42',
        podcast_description='A show about technology.',
        detection_notes='Host reads mid-roll ads after a chime.',
        episode_description='Today we talk cryptography and security.',
    )


class TestFormatIndexedTranscript:
    def test_indexes_and_gap_callouts(self):
        segments = [
            {'start': 0.0, 'end': 5.0, 'text': 'Welcome back.'},
            {'start': 5.4, 'end': 10.0, 'text': 'Today we discuss crypto.'},
            {'start': 12.2, 'end': 18.0, 'text': 'Brought to you by Acme.'},
            {'start': 21.5, 'end': 25.0, 'text': 'Now back to the show.'},
        ]
        lines = single_pass_detector.format_indexed_transcript(segments)
        assert lines == [
            '[0] Welcome back.',
            '[1] Today we discuss crypto.',
            '[gap of 2.2s (no transcript, likely silence, jingle, or unintelligible speech)]',
            '[2] Brought to you by Acme.',
            '[gap 3.5s]',
            '[3] Now back to the show.',
        ]

    def test_sweet_spot_speaker_tags_gaps_reanchor_and_unattributed(self):
        segments = [
            {'start': 0.0, 'end': 2.0, 'text': 'One'},
            {'start': 2.1, 'end': 4.0, 'text': 'Two'},
            {'start': 4.1, 'end': 6.0, 'text': 'Three'},
            {'start': 6.1, 'end': 8.0, 'text': 'Four'},
            {'start': 8.1, 'end': 10.0, 'text': 'Five'},
            {'start': 12.5, 'end': 14.0, 'text': 'Six after gap'},
            {'start': 14.1, 'end': 16.0, 'text': 'Seven unknown'},
            {'start': 16.1, 'end': 18.0, 'text': 'Eight back'},
        ]
        speakers = ['S0', 'S0', 'S0', 'S0', 'S1', 'S1', None, 'S1']
        lines = single_pass_detector.format_indexed_transcript(
            segments, segment_speakers=speakers, reanchor_interval=2
        )
        assert lines == [
            '[0, S0] One',
            '[1] Two',
            '[2] Three',
            '[3, S0] Four',
            '[4, S1] Five',
            '[gap of 2.5s (no transcript, likely silence, jingle, or unintelligible speech)]',
            '[5, S1] Six after gap',
            '[6] Seven unknown',
            '[7, S1] Eight back',
        ]

    def test_mismatched_speaker_length_falls_back_to_plain_ids(self):
        segments = [
            {'start': 0.0, 'end': 2.0, 'text': 'One'},
            {'start': 2.1, 'end': 4.0, 'text': 'Two'},
        ]
        assert single_pass_detector.format_indexed_transcript(
            segments, segment_speakers=['S0']
        ) == ['[0] One', '[1] Two']


class TestBuildHistoricalAdsContext:
    def test_uses_slug_and_dedupes_global_sponsors_and_formats_ctas(self):
        db = MagicMock()
        db.get_ad_patterns.return_value = [
            {
                'sponsor': 'Acme',
                'category': 'sponsor',
                'confirmation_count': 2,
                'text_template': 'Brought to you by Acme coffee.',
            },
            {
                'sponsor': 'Zeta',
                'category': 'sponsor',
                'confirmation_count': 10,
                'intro_variants': json.dumps(['This episode is supported by Zeta.']),
            },
        ]
        db.get_sponsor_segment_categories.return_value = {'zeta': 'cross_promo'}

        sponsor_service = MagicMock()
        sponsor_service.brand_mention_offsets.return_value = {
            'Zeta': [10],  # already covered by feed patterns
            'BetterHelp': [45, 90],
            'Squarespace': [120],
            'NoCtaBrand': [150],
        }
        sponsor_service.brand_rows.return_value = [
            {'name': 'Zeta', 'segment_category': 'sponsor', 'common_ctas': '["zeta.com"]'},
            {'name': 'BetterHelp', 'segment_category': 'sponsor', 'common_ctas': ['betterhelp.com/tech']},
            {'name': 'Squarespace', 'segment_category': 'sponsor', 'common_ctas': '["squarespace.com/tech"]'},
            {'name': 'NoCtaBrand', 'segment_category': 'sponsor', 'common_ctas': '[]'},
        ]

        segments = [{'start': 0.0, 'end': 10.0, 'text': 'Check out Zeta, BetterHelp, Squarespace, NoCtaBrand.'}]
        out = single_pass_detector.build_historical_ads_context('my-feed-slug', segments, db, sponsor_service)

        db.get_ad_patterns.assert_called_once_with(podcast_id='my-feed-slug', for_matching=True)
        assert '**Historical Ad Patterns:**' in out
        assert '**Sponsor Watchlist (non-exhaustive):**' in out
        # Zeta sorted ahead of Acme (10 confirmations vs 2) and mapped to cross_promo
        assert out.index('Zeta (cross_promo): "This episode is supported by Zeta."') < out.index(
            'Acme (sponsor): "Brought to you by Acme coffee."'
        )
        # Zeta excluded from global section because it's already in feed patterns
        global_section = out.split('**Sponsor Watchlist (non-exhaustive):**', 1)[1]
        assert 'Zeta' not in global_section
        assert 'BetterHelp (sponsor) — CTAs: betterhelp.com/tech' in global_section
        assert 'Squarespace (sponsor) — CTAs: squarespace.com/tech' in global_section
        assert 'NoCtaBrand (sponsor)' in global_section
        assert '[]' not in global_section

    def test_returns_empty_when_nothing_matches(self):
        db = MagicMock()
        db.get_ad_patterns.return_value = []
        db.get_sponsor_segment_categories.return_value = {}
        sponsor_service = MagicMock()
        sponsor_service.brand_mention_offsets.return_value = {}
        sponsor_service.brand_rows.return_value = []
        assert single_pass_detector.build_historical_ads_context(
            'slug', [{'start': 0.0, 'end': 5.0, 'text': 'Hello'}], db, sponsor_service
        ) == ''


class TestParseAndResolveSegments:
    def _segments_with_words(self):
        return [
            {
                'start': 0.0,
                'end': 10.0,
                'text': 'Good talk. Now a quick word from Acme Coffee.',
                'words': [
                    {'word': 'Good', 'start': 0.0, 'end': 0.4},
                    {'word': 'talk.', 'start': 0.4, 'end': 1.0},
                    {'word': 'Now', 'start': 5.0, 'end': 5.3},
                    {'word': 'a', 'start': 5.3, 'end': 5.4},
                    {'word': 'quick', 'start': 5.4, 'end': 5.8},
                    {'word': 'word', 'start': 5.8, 'end': 6.2},
                    {'word': 'from', 'start': 6.2, 'end': 6.5},
                    {'word': 'Acme', 'start': 6.5, 'end': 7.0},
                    {'word': 'Coffee.', 'start': 7.0, 'end': 10.0},
                ],
            },
            {
                'start': 10.0,
                'end': 25.0,
                'text': 'Use code POD at acme.com. Back to our interview.',
                'words': [
                    {'word': 'Use', 'start': 10.0, 'end': 10.4},
                    {'word': 'code', 'start': 10.4, 'end': 10.8},
                    {'word': 'POD', 'start': 10.8, 'end': 11.4},
                    {'word': 'at', 'start': 11.4, 'end': 11.7},
                    {'word': 'acme.com.', 'start': 11.7, 'end': 18.0},
                    {'word': 'Back', 'start': 19.0, 'end': 19.5},
                    {'word': 'to', 'start': 19.5, 'end': 19.8},
                    {'word': 'our', 'start': 19.8, 'end': 20.1},
                    {'word': 'interview.', 'start': 20.1, 'end': 25.0},
                ],
            },
            {'start': 25.0, 'end': 35.0, 'text': 'Subscribe on Patreon today!'},
            {'start': 35.0, 'end': 38.0, 'text': 'Short 3s blip.'},
        ]

    def test_one_sided_mid_cue_alignment_and_both_null(self):
        segs = self._segments_with_words()
        # One-sided start_text only (end_text is None)
        payload = json.dumps({
            'segments': [
                {
                    'start': 0,
                    'end': 1,
                    'start_text': 'Now a quick word from Acme',
                    'end_text': None,
                    'category': 'sponsor',
                    'reason': 'Acme sponsor read',
                    'sponsor_name': 'Acme Coffee',
                    'confidence': 0.95,
                },
                {
                    'start': 2,
                    'end': 2,
                    'start_text': None,
                    'end_text': None,
                    'category': 'self_promo',
                    'reason': 'Patreon plug',
                    'sponsor_name': 'Patreon',
                    'confidence': 0.88,
                },
            ]
        })
        ads = single_pass_detector.parse_and_resolve_segments(payload, segs, slug='s', episode_id='e')
        assert len(ads) == 2
        assert ads[0]['start'] == 5.0
        assert ads[0]['end'] == 25.0
        assert ads[0]['quote_aligned_start'] is True
        assert 'quote_aligned_end' not in ads[0]
        assert ads[0]['category'] == 'sponsor'
        assert ads[0]['sponsor'] == 'Acme Coffee'

        assert ads[1]['start'] == 25.0
        assert ads[1]['end'] == 35.0
        assert ads[1]['category'] == 'self_promo'

    def test_one_sided_end_text_only(self):
        segs = self._segments_with_words()
        payload = json.dumps({
            'segments': [{
                'start': 0,
                'end': 1,
                'start_text': None,
                'end_text': 'Use code POD at acme com',
                'category': 'sponsor',
                'reason': 'Acme read',
                'sponsor_name': 'Acme',
                'confidence': 0.92,
            }]
        })
        ads = single_pass_detector.parse_and_resolve_segments(payload, segs, slug='s', episode_id='e')
        assert len(ads) == 1
        assert ads[0]['start'] == 0.0
        assert ads[0]['end'] == 18.0
        assert ads[0]['quote_aligned_end'] is True
        assert 'quote_aligned_start' not in ads[0]

    def test_preserves_all_seven_categories_and_skips_ignored(self):
        segs = [{'start': i * 10.0, 'end': (i + 1) * 10.0, 'text': f'Seg {i}'} for i in range(12)]
        items = [
            {
                'start': idx,
                'end': idx,
                'start_text': None,
                'end_text': None,
                'category': cat,
                'reason': f'{cat} test',
                'sponsor_name': None,
                'confidence': 0.9,
            }
            for idx, cat in enumerate([*SEGMENT_CATEGORIES, 'main_content', 'transition', 'teaser'])
        ]
        ads = single_pass_detector.parse_and_resolve_segments(
            json.dumps({'segments': items}), segs, slug='s', episode_id='e'
        )
        assert [a['category'] for a in ads] == list(SEGMENT_CATEGORIES)

    def test_drops_invalid_indices_booleans_and_micro_blips(self):
        segs = self._segments_with_words()
        payload = json.dumps({
            'segments': [
                {'start': True, 'end': 1, 'start_text': None, 'end_text': None, 'category': 'sponsor', 'reason': 'bool', 'sponsor_name': None, 'confidence': 0.9},
                {'start': -1, 'end': 1, 'start_text': None, 'end_text': None, 'category': 'sponsor', 'reason': 'neg', 'sponsor_name': None, 'confidence': 0.9},
                {'start': 2, 'end': 1, 'start_text': None, 'end_text': None, 'category': 'sponsor', 'reason': 'inv', 'sponsor_name': None, 'confidence': 0.9},
                {'start': 0, 'end': 99, 'start_text': None, 'end_text': None, 'category': 'sponsor', 'reason': 'oob', 'sponsor_name': None, 'confidence': 0.9},
                {'start': 3, 'end': 3, 'start_text': None, 'end_text': None, 'category': 'sponsor', 'reason': '3s blip', 'sponsor_name': None, 'confidence': 0.9},
            ]
        })
        ads = single_pass_detector.parse_and_resolve_segments(payload, segs, slug='s', episode_id='e')
        assert ads == []

    @pytest.mark.parametrize('bad_json', [
        '{"segments": [',
        'not json at all',
        '[]',
        '{"ads": []}',
    ])
    def test_rejects_malformed_or_non_schema_json(self, bad_json):
        segs = self._segments_with_words()
        with pytest.raises((ValueError, json.JSONDecodeError)):
            single_pass_detector.parse_and_resolve_segments(bad_json, segs)


class TestFilterCandidates:
    def test_filters_false_positives_action_map_and_confidence_holds(self):
        cands = [
            {'start': 10.0, 'end': 40.0, 'confidence': 0.95, 'category': 'sponsor'},
            {'start': 50.0, 'end': 80.0, 'confidence': 0.95, 'category': 'sponsor'},
            {'start': 90.0, 'end': 120.0, 'confidence': 0.65, 'category': 'sponsor'},
            {'start': 130.0, 'end': 150.0, 'confidence': 0.95, 'category': 'self_promo'},
            {'start': 160.0, 'end': 180.0, 'confidence': 0.95, 'category': 'intro'},
            {'start': 190.0, 'end': 210.0, 'confidence': 0.95, 'category': 'outro'},
        ]
        fps = [{'start': 12.0, 'end': 38.0}]
        action_map = {
            'sponsor': 'remove',
            'self_promo': 'beep',
            'intro': 'keep',
            'outro': 'mark',
        }
        to_remove, all_ads = single_pass_detector.filter_single_pass_candidates(
            cands,
            false_positives=fps,
            min_cut_confidence=0.8,
            hold_for_review=True,
            segment_actions=action_map,
        )
        # Confident sponsor (remove) and self_promo (beep) cut immediately even with hold_for_review=True
        assert [(a['start'], a['action_applied']) for a in to_remove] == [
            (50.0, 'remove'),
            (130.0, 'beep'),
        ]
        assert all(not a.get('held_for_review') for a in to_remove)
        assert [a['validation_decision'] for a in to_remove] == ['accept', 'accept']

        assert len(all_ads) == 6
        assert all_ads[0]['validation_decision'] == 'rejected'
        assert all_ads[0]['rejection_reason'] == 'user_false_positive'
        assert all_ads[0]['was_cut'] is False

        assert all_ads[2]['held_for_review'] is True
        assert all_ads[2]['hold_reason'] == 'low_confidence'
        assert all_ads[2]['validation_decision'] == 'review'
        assert all_ads[2]['was_cut'] is False

        assert all_ads[4]['action_applied'] == 'keep'
        assert all_ads[4]['validation_decision'] == 'keep'
        assert all_ads[4]['was_cut'] is False
        assert not all_ads[4].get('held_for_review')

        assert all_ads[5]['action_applied'] == 'mark'
        assert all_ads[5]['validation_decision'] == 'keep'
        assert all_ads[5]['was_cut'] is False
        assert not all_ads[5].get('held_for_review')

    def test_low_confidence_not_marked_held_when_hold_for_review_false(self):
        cands = [{'start': 90.0, 'end': 120.0, 'confidence': 0.65, 'category': 'sponsor'}]
        to_remove, all_ads = single_pass_detector.filter_single_pass_candidates(
            cands, false_positives=[], min_cut_confidence=0.8, hold_for_review=False
        )
        assert to_remove == []
        assert len(all_ads) == 1
        assert all_ads[0]['validation_decision'] == 'review'
        assert all_ads[0]['was_cut'] is False
        assert not all_ads[0].get('held_for_review')


class TestPromptAndSchema:
    def test_schema_uses_seven_categories_descriptions_and_reasoning_order(self):
        item_schema = single_pass_detector.SINGLE_PASS_JSON_SCHEMA['properties']['segments']['items']
        props = item_schema['properties']
        assert props['category']['enum'] == list(SEGMENT_CATEGORIES)
        for name, prop in props.items():
            assert prop.get('description'), f"Missing description on {name}"
        keys = list(props.keys())
        assert keys.index('reason') < keys.index('category')
        assert keys.index('reason') < keys.index('confidence')

    def test_single_pass_system_prompt_is_lean_indexed(self):
        db = MagicMock()
        db.get_setting.return_value = None
        base = single_pass_detector.get_single_pass_system_prompt(db)
        assert 'Common Sponsors' not in base
        assert '[192.3-197.8]' not in base
        assert '[41, S0]' in base
        assert 'supporting evidence only' in base.lower()
        assert '"end_text":null' in base

    def test_single_pass_system_prompt_honors_override(self):
        override = (
            'Always flag charity PSAs.\n'
            '<!-- hidden -->\n'
            '{output_format}\n'
        )
        db = MagicMock()
        db.get_setting.side_effect = (lambda key: override if key == 'system_prompt_override' else None)
        with_override = single_pass_detector.get_single_pass_system_prompt(db)
        assert '## Boundary Rules' in with_override
        assert '## Example' in with_override
        assert with_override.index('Always flag charity PSAs.') > with_override.index('## Example')
        assert 'hidden' not in with_override
        assert json.dumps(single_pass_detector.SINGLE_PASS_JSON_SCHEMA, indent=2) in with_override


class TestDetectEpisode:
    def test_calls_system_prompt_and_unconditional_json_schema(self):
        ctx = _make_ctx()
        segs = [{'start': 0.0, 'end': 30.0, 'text': 'Sponsored by BetterHelp.'}]
        ad_det = MagicMock()
        ad_det._client_for_pass.return_value = MagicMock()
        ad_det._apply_sponsor_segment_categories.side_effect = lambda ads, *a: ads

        db = MagicMock()
        db.get_ad_patterns.return_value = []
        db.get_sponsor_segment_categories.return_value = {}
        db.get_setting.side_effect = (lambda key: 'Custom note for single pass.'
                                      if key == 'system_prompt_override' else None)
        sponsor_service = MagicMock()
        sponsor_service.brand_mention_offsets.return_value = {}
        sponsor_service.brand_rows.return_value = []

        live = SimpleNamespace(
            model='gemini-4-hydrogen', provider='gemini', credential_slot='primary',
            timeout=120.0, max_retries=2, route={},
        )
        llm_resp = SimpleNamespace(content=json.dumps({
            'segments': [{
                'start': 0,
                'end': 0,
                'start_text': None,
                'end_text': None,
                'sponsor_name': 'BetterHelp',
                'reason': 'BetterHelp read',
                'category': 'sponsor',
                'confidence': 0.94,
            }]
        }))

        with patch.object(single_pass_detector, 'live_route_params', return_value=live), \
             patch.object(single_pass_detector, 'resolve_stage_tunables', return_value=(4096, 0.0, 'low')), \
             patch.object(single_pass_detector, 'call_llm_for_window', return_value=(llm_resp, None)) as call_mock:
            result = single_pass_detector.detect_episode(
                ctx, segs, db=db, sponsor_service=sponsor_service, ad_detector=ad_det
            )

        ad_det.get_system_prompt.assert_not_called()
        kwargs = call_mock.call_args.kwargs
        assert kwargs['system_prompt'] == single_pass_detector.get_single_pass_system_prompt(db)
        assert 'Custom note for single pass.' in kwargs['system_prompt']
        assert kwargs['response_format'] == {
            'type': 'json_schema',
            'json_schema': {
                'name': 'ad_detection',
                'strict': True,
                'schema': single_pass_detector.SINGLE_PASS_JSON_SCHEMA,
            },
        }
        assert result['status'] == 'success'
        assert len(result['ads']) == 1
        assert result['ads'][0]['sponsor'] == 'BetterHelp'

    def test_classifies_rate_limit_and_missing_model_failures(self):
        ctx = _make_ctx()
        segs = [{'start': 0.0, 'end': 30.0, 'text': 'Hello'}]
        ad_det = MagicMock()
        ad_det.get_system_prompt.return_value = 'SYS'
        ad_det._client_for_pass.return_value = MagicMock()
        db = MagicMock()
        db.get_ad_patterns.return_value = []
        db.get_sponsor_segment_categories.return_value = {}
        db.get_setting.return_value = None
        sponsor_service = MagicMock()
        sponsor_service.brand_mention_offsets.return_value = {}
        sponsor_service.brand_rows.return_value = []

        with patch.object(single_pass_detector, 'live_route_params', side_effect=ModelNotConfiguredError('claude_model')):
            res_missing = single_pass_detector.detect_episode(
                ctx, segs, db=db, sponsor_service=sponsor_service, ad_detector=ad_det
            )
        assert res_missing['status'] == 'failed'
        assert res_missing['model_not_configured'] is True

        live = SimpleNamespace(
            model='gemini-4-hydrogen', provider='gemini', credential_slot='primary',
            timeout=120.0, max_retries=2, route={},
        )
        rate_err = ProviderRateLimitedError('429 hold', retry_after_seconds=60.0, provider_key='gemini')
        with patch.object(single_pass_detector, 'live_route_params', return_value=live), \
             patch.object(single_pass_detector, 'resolve_stage_tunables', return_value=(4096, 0.0, None)), \
             patch.object(single_pass_detector, 'call_llm_for_window', return_value=(None, rate_err)):
            res_rate = single_pass_detector.detect_episode(
                ctx, segs, db=db, sponsor_service=sponsor_service, ad_detector=ad_det
            )
        assert res_rate['status'] == 'failed'
        assert res_rate['rate_limited_hold'] is True
        assert res_rate['retry_after_seconds'] == 60.0

    def test_diarization_enrichment_and_fallback(self, monkeypatch):
        from speaker_diarizer import DiarizationSummary, SpeakerStat

        ctx = _make_ctx()
        segs = [
            {'start': 0.0, 'end': 10.0, 'text': 'Host intro.'},
            {'start': 10.0, 'end': 40.0, 'text': 'Sponsored by BetterHelp.'},
        ]
        ad_det = MagicMock()
        ad_det._client_for_pass.return_value = MagicMock()
        ad_det._apply_sponsor_segment_categories.side_effect = lambda ads, *a: ads
        db = MagicMock()
        db.get_ad_patterns.return_value = []
        db.get_sponsor_segment_categories.return_value = {}
        db.get_setting.return_value = None
        sponsor_service = MagicMock()
        sponsor_service.brand_mention_offsets.return_value = {}
        sponsor_service.brand_rows.return_value = []
        live = SimpleNamespace(
            model='gemini-4-hydrogen', provider='gemini', credential_slot='primary',
            timeout=120.0, max_retries=2, route={},
        )
        llm_resp = SimpleNamespace(content=json.dumps({'segments': []}))
        fake_diar = DiarizationSummary(
            segment_speakers=['S0', 'S1'],
            speakers=[
                SpeakerStat('S0', 10.0, 0.25, 1),
                SpeakerStat('S1', 30.0, 0.75, 1),
            ],
            stats={'speaker_count': 2, 'total_seconds': 1.2, 'inference_seconds': 0.8, 'device': 'cpu'},
        )

        # Enabled + audio_path triggers diarization and includes tags + summary.
        with patch.object(single_pass_detector, 'live_route_params', return_value=live), \
             patch.object(single_pass_detector, 'resolve_stage_tunables', return_value=(4096, 0.0, None)), \
             patch.object(single_pass_detector.speaker_diarizer, 'diarize_segments', return_value=fake_diar) as diar_mock, \
             patch.object(single_pass_detector, 'call_llm_for_window', return_value=(llm_resp, None)) as call_mock:
            res = single_pass_detector.detect_episode(
                ctx, segs, db=db, sponsor_service=sponsor_service, ad_detector=ad_det,
                audio_path='/tmp/fake.mp3',
            )
        diar_mock.assert_called_once()
        prompt_sent = call_mock.call_args.kwargs['prompt']
        assert 'Detected Speakers (supporting evidence only)' in prompt_sent
        assert '[0, S0] Host intro.' in prompt_sent
        assert '[1, S1] Sponsored by BetterHelp.' in prompt_sent
        assert res['detection_stats']['diarization'] == fake_diar.stats

        # Disabled via env skips diarization completely.
        monkeypatch.setenv('SINGLE_PASS_DIARIZATION_ENABLED', 'false')
        with patch.object(single_pass_detector, 'live_route_params', return_value=live), \
             patch.object(single_pass_detector, 'resolve_stage_tunables', return_value=(4096, 0.0, None)), \
             patch.object(single_pass_detector.speaker_diarizer, 'diarize_segments') as diar_mock, \
             patch.object(single_pass_detector, 'call_llm_for_window', return_value=(llm_resp, None)) as call_mock:
            res_off = single_pass_detector.detect_episode(
                ctx, segs, db=db, sponsor_service=sponsor_service, ad_detector=ad_det,
                audio_path='/tmp/fake.mp3',
            )
        diar_mock.assert_not_called()
        assert '[0] Host intro.' in call_mock.call_args.kwargs['prompt']
        assert 'diarization' not in res_off['detection_stats']

        # Graceful fallback when diarize_segments returns None.
        monkeypatch.delenv('SINGLE_PASS_DIARIZATION_ENABLED')
        with patch.object(single_pass_detector, 'live_route_params', return_value=live), \
             patch.object(single_pass_detector, 'resolve_stage_tunables', return_value=(4096, 0.0, None)), \
             patch.object(single_pass_detector.speaker_diarizer, 'diarize_segments', return_value=None), \
             patch.object(single_pass_detector, 'call_llm_for_window', return_value=(llm_resp, None)) as call_mock:
            res_none = single_pass_detector.detect_episode(
                ctx, segs, db=db, sponsor_service=sponsor_service, ad_detector=ad_det,
                audio_path='/tmp/fake.mp3',
            )
        assert res_none['status'] == 'success'
        assert '[0] Host intro.' in call_mock.call_args.kwargs['prompt']

    def test_diarization_cache_hit_miss_stale_and_dai_guard(self):
        from speaker_diarizer import DiarizationSummary, SpeakerStat, segments_fingerprint

        ctx = _make_ctx()
        segs = [
            {'start': 0.0, 'end': 10.0, 'text': 'Host intro.'},
            {'start': 10.0, 'end': 40.0, 'text': 'Sponsored by BetterHelp.'},
        ]
        seg_hash = segments_fingerprint(segs)
        ad_det = MagicMock()
        ad_det._client_for_pass.return_value = MagicMock()
        ad_det._apply_sponsor_segment_categories.side_effect = lambda ads, *a: ads
        sponsor_service = MagicMock()
        sponsor_service.brand_mention_offsets.return_value = {}
        sponsor_service.brand_rows.return_value = []
        live = SimpleNamespace(
            model='gemini-4-hydrogen', provider='gemini', credential_slot='primary',
            timeout=120.0, max_retries=2, route={},
        )
        llm_resp = SimpleNamespace(content=json.dumps({'segments': []}))
        saved_summary = DiarizationSummary(
            segment_speakers=['S0', 'S1'],
            speakers=[
                SpeakerStat('S0', 10.0, 0.25, 1),
                SpeakerStat('S1', 30.0, 0.75, 1),
            ],
            stats={'speaker_count': 2, 'total_seconds': 1.2, 'inference_seconds': 0.8, 'device': 'cpu'},
        )
        saved_payload = saved_summary.to_dict(segments_hash=seg_hash)

        def _make_db(stored):
            d = MagicMock()
            d.get_ad_patterns.return_value = []
            d.get_sponsor_segment_categories.return_value = {}
            d.get_setting.return_value = None
            d.get_diarization.return_value = stored
            return d

        # 1. Cache hit reuses stored diarization even when audio_path=None / audio_matches_transcript=False.
        db_hit = _make_db(saved_payload)
        with patch.object(single_pass_detector, 'live_route_params', return_value=live), \
             patch.object(single_pass_detector, 'resolve_stage_tunables', return_value=(4096, 0.0, None)), \
             patch.object(single_pass_detector.speaker_diarizer, 'diarize_segments') as diar_mock, \
             patch.object(single_pass_detector, 'call_llm_for_window', return_value=(llm_resp, None)) as call_mock:
            res_hit = single_pass_detector.detect_episode(
                ctx, segs, db=db_hit, sponsor_service=sponsor_service, ad_detector=ad_det,
                audio_path=None, audio_matches_transcript=False,
            )
        diar_mock.assert_not_called()
        db_hit.save_diarization.assert_not_called()
        assert '[0, S0] Host intro.' in call_mock.call_args.kwargs['prompt']
        assert res_hit['detection_stats']['diarization']['cached'] is True

        # 2. Cache miss + audio_matches_transcript=True computes and persists.
        db_miss = _make_db(None)
        with patch.object(single_pass_detector, 'live_route_params', return_value=live), \
             patch.object(single_pass_detector, 'resolve_stage_tunables', return_value=(4096, 0.0, None)), \
             patch.object(single_pass_detector.speaker_diarizer, 'diarize_segments', return_value=saved_summary) as diar_mock, \
             patch.object(single_pass_detector, 'call_llm_for_window', return_value=(llm_resp, None)):
            single_pass_detector.detect_episode(
                ctx, segs, db=db_miss, sponsor_service=sponsor_service, ad_detector=ad_det,
                audio_path='/tmp/orig.mp3', audio_matches_transcript=True,
            )
        diar_mock.assert_called_once()
        db_miss.save_diarization.assert_called_once_with(ctx.slug, ctx.episode_id, saved_payload)

        # 3. Cache miss + audio_matches_transcript=False (reused transcript + fresh DAI download) skips diarization.
        db_dai = _make_db(None)
        with patch.object(single_pass_detector, 'live_route_params', return_value=live), \
             patch.object(single_pass_detector, 'resolve_stage_tunables', return_value=(4096, 0.0, None)), \
             patch.object(single_pass_detector.speaker_diarizer, 'diarize_segments') as diar_mock, \
             patch.object(single_pass_detector, 'call_llm_for_window', return_value=(llm_resp, None)) as call_mock:
            res_dai = single_pass_detector.detect_episode(
                ctx, segs, db=db_dai, sponsor_service=sponsor_service, ad_detector=ad_det,
                audio_path='/tmp/redownloaded.mp3', audio_matches_transcript=False,
            )
        diar_mock.assert_not_called()
        db_dai.save_diarization.assert_not_called()
        assert '[0] Host intro.' in call_mock.call_args.kwargs['prompt']
        assert 'diarization' not in res_dai['detection_stats']

        # 4. Stale hash (e.g. after hole repair) ignores cached entry and recomputes when audio matches.
        stale_payload = {**saved_payload, 'segments_hash': 'deadbeef00000000'}
        db_stale = _make_db(stale_payload)
        with patch.object(single_pass_detector, 'live_route_params', return_value=live), \
             patch.object(single_pass_detector, 'resolve_stage_tunables', return_value=(4096, 0.0, None)), \
             patch.object(single_pass_detector.speaker_diarizer, 'diarize_segments', return_value=saved_summary) as diar_mock, \
             patch.object(single_pass_detector, 'call_llm_for_window', return_value=(llm_resp, None)):
            single_pass_detector.detect_episode(
                ctx, segs, db=db_stale, sponsor_service=sponsor_service, ad_detector=ad_det,
                audio_path='/tmp/orig.mp3', audio_matches_transcript=True,
            )
        diar_mock.assert_called_once()
        db_stale.save_diarization.assert_called_once_with(ctx.slug, ctx.episode_id, saved_payload)

    def test_diarization_logs_speaker_summary_at_debug(self, caplog):
        import logging
        from speaker_diarizer import DiarizationSummary, SpeakerStat, segments_fingerprint

        ctx = _make_ctx()
        speaker_count = single_pass_detector.DIARIZATION_MAX_SUMMARY_SPEAKERS + 2
        segs = [
            {'start': float(i * 5), 'end': float(i * 5 + 5), 'text': f'Segment {i} words here.'}
            for i in range(speaker_count)
        ] + [{'start': float(speaker_count * 5), 'end': float(speaker_count * 5 + 2), 'text': 'Music.'}]
        seg_hash = segments_fingerprint(segs)
        speakers = [
            SpeakerStat(f'S{i}', 5.0, 1.0 / speaker_count, 1)
            for i in range(speaker_count)
        ]
        seg_speakers = [f'S{i}' for i in range(speaker_count)] + [None]
        summary = DiarizationSummary(
            segment_speakers=seg_speakers,
            speakers=speakers,
            stats={'speaker_count': speaker_count, 'total_seconds': 1.0, 'inference_seconds': 0.7, 'device': 'cpu'},
        )
        stored = summary.to_dict(segments_hash=seg_hash)

        def _make_db(cached_payload):
            d = MagicMock()
            d.get_setting.return_value = None
            d.get_diarization.return_value = cached_payload
            return d

        with caplog.at_level(logging.DEBUG, logger='podcast.claude'):
            with patch.object(single_pass_detector.speaker_diarizer, 'diarize_segments', return_value=summary):
                single_pass_detector._resolve_diarization(
                    segs, slug=ctx.slug, episode_id=ctx.episode_id, db=_make_db(None),
                    audio_path='/tmp/orig.mp3', audio_matches_transcript=True,
                )
            fresh_msgs = [r.message for r in caplog.records if r.levelno == logging.DEBUG]
            caplog.clear()
            single_pass_detector._resolve_diarization(
                segs, slug=ctx.slug, episode_id=ctx.episode_id, db=_make_db(stored),
                audio_path=None, audio_matches_transcript=False,
            )
            cached_msgs = [r.message for r in caplog.records if r.levelno == logging.DEBUG]

        assert len(fresh_msgs) == 1
        assert f'Single-pass diarization speaker summary ({speaker_count} speakers, 1/{len(segs)} unassigned, cached=False)' in fresh_msgs[0]
        assert 'S0: 00:05' in fresh_msgs[0]
        assert '1 turns, 1 cues, 4 words' in fresh_msgs[0]
        assert f'S{speaker_count - 1}: 00:05' in fresh_msgs[0]

        assert len(cached_msgs) == 1
        assert f'Single-pass diarization speaker summary ({speaker_count} speakers, 1/{len(segs)} unassigned, cached=True)' in cached_msgs[0]
        assert f'S{speaker_count - 1}: 00:05' in cached_msgs[0]


class TestSinglePassPipelineIntegration:
    def test_single_pass_mode_bypasses_heuristics_and_cuts_expected_segments(self):
        fake_ads = [
            {
                'start': 0.0, 'end': 10.0, 'duration': 10.0,
                'category': 'intro', 'sponsor': None, 'confidence': 0.9,
                'detection_stage': 'single_pass', 'pass': 1, 'source': 'single_pass',
                'validation_decision': 'cut',
            },
            {
                'start': 30.0, 'end': 60.0, 'duration': 30.0,
                'category': 'sponsor', 'sponsor': 'Acme', 'confidence': 0.95,
                'detection_stage': 'single_pass', 'pass': 1, 'source': 'single_pass',
                'validation_decision': 'cut',
            },
        ]
        seen_cuts = []
        orig_stamp = keep_rules._stamp_and_carve_cuts

        def spy_stamp(*args, **kwargs):
            res = orig_stamp(*args, **kwargs)
            seen_cuts.extend(res)
            return res

        with ExitStack() as stack:
            sp_detect = stack.enter_context(patch.object(
                single_pass_detector, 'detect_episode',
                return_value={'status': 'success', 'ads': fake_ads, 'detection_stats': {'claude_matches': 2, 'single_pass': True}},
            ))
            tdiff = stack.enter_context(patch.object(signals, '_run_transcript_diff'))
            hold_share = stack.enter_context(patch.object(cuts, '_hold_high_cut_share', side_effect=lambda ads, *a, **k: ads))
            clamp = stack.enter_context(patch.object(detect, '_clamp_short_asks', side_effect=lambda ads, *a, **k: ads))
            cap_ends = stack.enter_context(patch.object(cuts, '_cap_slot_ends_at_resumed_speech'))
            snap_words = stack.enter_context(patch.object(
                cuts, '_snap_cut_edges_to_words',
                side_effect=lambda _s, _e, ads, *a, **k: ads,
            ))
            anchor_cues = stack.enter_context(patch.object(cuts, '_anchor_cue_blocks'))
            stack.enter_context(patch.object(
                processing, 'resolve_ad_detection_exclude_start_seconds', return_value=0.0
            ))
            stack.enter_context(patch.object(
                processing, 'resolve_hold_for_review', return_value=True
            ))
            stack.enter_context(patch.object(keep_rules, '_stamp_and_carve_cuts', side_effect=spy_stamp))

            m = _run_pipeline(_row(mode=DETECTION_MODE_SINGLE_PASS), enable_ad_review=True)

        assert m['result'] is True
        sp_detect.assert_called_once()
        tdiff.assert_not_called()
        m['diff_fetch'].assert_not_called()
        m['analyze'].assert_not_called()
        m['detect'].assert_not_called()
        m['refine'].assert_not_called()
        m['reviewer'].assert_not_called()
        hold_share.assert_not_called()
        clamp.assert_not_called()
        cap_ends.assert_not_called()
        snap_words.assert_called_once()
        assert 'precise_cut_edges' in snap_words.call_args.kwargs
        anchor_cues.assert_not_called()
        assert m['verify'].call_args.kwargs['skip_verification'] is True

        run_stats = m['finalize'].call_args.kwargs['run_stats']
        assert run_stats['processed_mode'] == 'single_pass'
        assert run_stats['single_pass'] is True
        assert run_stats['verification_skipped'] is True
        assert run_stats['audio_analysis_skipped'] is True
        assert run_stats['detected'] == 2
        assert run_stats['stage_hits']['llm'] == 2
        assert len(seen_cuts) == 2
        assert all(c['action_applied'] == 'remove' for c in seen_cuts)
        assert all(not c.get('held_for_review') for c in seen_cuts)

    def test_single_pass_withholds_keep_category_from_audio_processor(self):
        fake_ads = [
            {
                'start': 0.0, 'end': 10.0, 'duration': 10.0,
                'category': 'intro', 'sponsor': None, 'confidence': 0.9,
                'detection_stage': 'single_pass', 'pass': 1, 'source': 'single_pass',
                'validation_decision': 'cut',
            },
            {
                'start': 30.0, 'end': 60.0, 'duration': 30.0,
                'category': 'sponsor', 'sponsor': 'Acme', 'confidence': 0.95,
                'detection_stage': 'single_pass', 'pass': 1, 'source': 'single_pass',
                'validation_decision': 'cut',
            },
        ]
        keep_ads, candidate_ads = processing.keep_rules._partition_keep_ads(
            fake_ads, {'intro': 'keep', 'sponsor': 'remove'}
        )
        assert [a['category'] for a in keep_ads] == ['intro']
        assert keep_ads[0]['was_cut'] is False
        assert keep_ads[0]['action_applied'] == 'keep'
        to_remove, _ = single_pass_detector.filter_single_pass_candidates(
            candidate_ads, false_positives=[], min_cut_confidence=0.8, hold_for_review=False
        )
        assert [a['category'] for a in to_remove] == ['sponsor']

    def test_single_pass_errors_when_llm_disabled_before_transcribe(self):
        with patch.object(processing, 'llm_disabled', return_value=True), \
             patch.object(single_pass_detector, 'detect_episode') as sp_detect, \
             patch.object(processing.failure, '_handle_processing_failure') as fail_handler:
            m = _run_pipeline(_row(mode=DETECTION_MODE_SINGLE_PASS))

        assert m['result'] is False
        m['dat'].assert_not_called()
        sp_detect.assert_not_called()
        fail_handler.assert_called_once()
        exc = fail_handler.call_args.args[5]
        assert isinstance(exc, ValueError)
        assert 'requires an LLM' in str(exc)

    def test_retry_ad_detection_raises_llm_disabled_for_single_pass(self, app_client):
        import api.episodes.runs as runs_api

        with app_client.session_transaction() as sess:
            sess['authenticated'] = True
        app_client.get('/api/v1/auth/status')
        headers = {}
        for cookie in app_client._cookies.values():
            if cookie.key == 'minuspod_csrf':
                headers['X-CSRF-Token'] = cookie.value

        mock_db = MagicMock()
        mock_db.get_podcast_row.return_value = {
            'id': 1, 'slug': 'tech-pod', 'detection_mode': DETECTION_MODE_SINGLE_PASS,
        }
        mock_db.get_episode.return_value = {'episode_id': 'aa11bb22cc33'}

        with patch.object(runs_api, 'get_database', return_value=mock_db), \
             patch.object(runs_api, 'get_storage', return_value=MagicMock()), \
             patch.object(runs_api, 'llm_disabled', return_value=True):
            resp = app_client.post('/api/v1/feeds/tech-pod/episodes/aa11bb22cc33/retry-ad-detection', headers=headers)

        assert resp.status_code == 409, resp.get_json()
        payload = resp.get_json()
        assert payload['code'] == 'llm_disabled'

    def test_single_pass_defers_to_sponsorblock_only_like_standard(self):
        yt_run = SimpleNamespace(
            mode='sponsorblock',
            marks_only=True,
            audio_path='/tmp/yt.mp3',
            segments=[],
            markers=[{'start': 10.0, 'end': 30.0, 'category': 'sponsor', 'sponsor': 'Acme', 'confidence': 1.0}],
            note=None,
        )
        with patch.object(processing, 'is_youtube_feed', return_value=True), \
             patch.object(processing.sb_stage, 'acquire', return_value=yt_run), \
             patch.object(processing.sb_stage, 'after_success'), \
             patch.object(processing, 'llm_disabled', return_value=True), \
             patch.object(single_pass_detector, 'detect_episode') as sp_detect:
            m = _run_pipeline(_row(mode=DETECTION_MODE_SINGLE_PASS))

        assert m['result'] is True
        sp_detect.assert_not_called()
        run_stats = m['finalize'].call_args.kwargs['run_stats']
        assert 'single_pass' not in run_stats
        assert run_stats['processed_mode'] == 'sponsorblock'
        assert run_stats['verification_skipped'] is True


class TestSinglePassRecutBypass:
    @staticmethod
    def _sp_marker(start, end, sponsor, reason, confidence=0.95, **extra):
        return {
            'start': start, 'end': end, 'duration': round(end - start, 2),
            'category': 'sponsor', 'sponsor': sponsor, 'confidence': confidence,
            'reason': reason, 'detection_stage': single_pass_detector.SINGLE_PASS_STAGE,
            'pass': 1, 'source': single_pass_detector.SINGLE_PASS_STAGE,
            'was_cut': True, 'action_applied': 'remove', **extra,
        }

    @pytest.mark.parametrize(
        'podcast_row, episode_extra, stage',
        [
            ({'id': 42, 'detection_mode': DETECTION_MODE_SINGLE_PASS}, {}, 'single_pass'),
            ({'id': 42, 'detection_mode': 'blacklist'}, {'processed_mode': 'single_pass'}, 'single_pass'),
            ({'id': 42, 'detection_mode': 'blacklist'}, {}, 'single_pass'),
        ],
    )
    def test_recut_bypasses_validator_and_preserves_distinct_markers(
        self, monkeypatch, podcast_row, episode_extra, stage,
    ):
        from main_app.pipeline import recut

        markers = [
            self._sp_marker(54.8, 87.76, 'ADT', 'ADT read', detection_stage=stage),
            self._sp_marker(87.76, 117.1, 'Mazda', 'Mazda read', detection_stage=stage),
            self._sp_marker(580.0, 595.0, 'SVS', 'Trailing spot', detection_stage=stage, confidence=0.92),
        ]
        episode_row = {'ad_markers_json': json.dumps(markers), **episode_extra}
        monkeypatch.setattr(processing.db, 'get_episode', lambda s, e: episode_row)
        monkeypatch.setattr(processing.db, 'get_podcast_by_slug', lambda s: podcast_row)
        monkeypatch.setattr(processing.db, 'get_podcast_row', lambda s: podcast_row)
        monkeypatch.setattr(processing.db, 'get_episode_corrections', lambda pid, eid: [])
        monkeypatch.setattr(
            processing.db, 'resolve_segment_actions',
            lambda s, **kw: {'sponsor': 'remove', 'self_promo': 'remove'},
        )

        with patch.object(detect, '_build_validator') as build_validator:
            ads_to_remove, all_ads, keep_ads, rejects = recut._build_recut_ad_list(
                'slug', 'ep', [], 600.0, '', 0.80,
                corrections=([], []), episode_row=episode_row, podcast_row=podcast_row,
            )

        build_validator.assert_not_called()
        assert keep_ads == []
        assert rejects == []
        assert len(all_ads) == 3
        assert len(ads_to_remove) == 3
        assert all(not a.get('merged_distinct_ads') for a in all_ads)
        assert [(a['start'], a['end'], a['sponsor'], a['confidence']) for a in all_ads] == [
            (54.8, 87.76, 'ADT', 0.95),
            (87.76, 117.1, 'Mazda', 0.95),
            (580.0, 595.0, 'SVS', 0.92),  # not extended to 600.0
        ]

    def test_filter_single_pass_recut_ads_handles_user_overrides_and_holds(self):
        markers = [
            self._sp_marker(54.8, 87.76, 'ADT', 'ADT read'),
            self._sp_marker(87.76, 117.1, 'Mazda', 'Mazda read'),
            self._sp_marker(
                150.0, 180.0, None, 'Held confirm', category='self_promo',
                confidence=0.75, was_cut=False, held_for_review=True, hold_reason='low_confidence',
            ),
            self._sp_marker(
                200.0, 240.0, 'Trimmed', 'Trimmed confirm',
                confidence=0.75, was_cut=False, held_for_review=True, hold_reason='low_confidence',
            ),
            self._sp_marker(
                260.0, 290.0, None, 'Stays held', category='self_promo',
                confidence=0.70, was_cut=False, held_for_review=True, hold_reason='low_confidence',
            ),
            {'start': 300.0, 'end': 330.0, 'category': 'sponsor', 'sponsor': 'Manual',
             'confidence': 1.0, 'reason': 'Manual add', 'detection_stage': 'manual', 'was_cut': False},
            self._sp_marker(350.0, 380.0, 'FlippedHi', 'Was keep', confidence=0.90, was_cut=False),
            self._sp_marker(400.0, 430.0, 'FlippedLo', 'Was keep low', confidence=0.70, was_cut=False),
        ]
        confirmed = [
            {'start': 150.0, 'end': 180.0},
            {'start': 200.0, 'end': 240.0, 'confirmed_span': {'start': 210.0, 'end': 230.0}},
        ]
        to_remove, all_ads = single_pass_detector.filter_single_pass_recut_ads(
            markers,
            episode_duration=600.0,
            false_positives=[{'start': 54.8, 'end': 87.76}],
            confirmed_corrections=confirmed,
            min_cut_confidence=0.80,
            hold_for_review=True,
            segment_actions={'sponsor': 'remove', 'self_promo': 'remove'},
        )

        by_sponsor = {(a.get('sponsor') or a.get('reason')): a for a in all_ads}
        assert by_sponsor['ADT']['validation']['decision'] == 'REJECT'
        assert by_sponsor['ADT']['was_cut'] is False
        assert by_sponsor['Mazda']['validation_decision'] == 'accept'
        assert by_sponsor['Held confirm']['validation']['user_confirmed'] is True
        assert (by_sponsor['Trimmed']['start'], by_sponsor['Trimmed']['end']) == (210.0, 230.0)
        assert by_sponsor['Stays held']['held_for_review'] is True
        assert by_sponsor['Stays held']['validation']['decision'] == 'REVIEW'
        assert by_sponsor['Manual']['validation_decision'] == 'accept'
        assert by_sponsor['FlippedHi']['validation_decision'] == 'accept'
        assert by_sponsor['FlippedLo']['held_for_review'] is True
        assert by_sponsor['FlippedLo']['validation']['decision'] == 'REVIEW'
        assert [(a['start'], a['end']) for a in to_remove] == [
            (87.76, 117.1), (150.0, 180.0), (210.0, 230.0), (300.0, 330.0), (350.0, 380.0),
        ]

    def test_recut_episode_runs_word_snap_for_single_pass(self, tmp_path, monkeypatch):
        import time
        from main_app.pipeline import common, finalize, publish, recut

        original = tmp_path / 'original.mp3'
        original.write_bytes(b'x')
        podcast_row = {'id': 42, 'slug': 'sp-feed', 'detection_mode': DETECTION_MODE_SINGLE_PASS}
        ep_row = {
            'id': 'ep-1', 'podcast_id': 42, 'processed_mode': 'single_pass',
            'processed_version': 1, 'has_transcript': 1,
            'ad_markers_json': json.dumps([
                self._sp_marker(54.8, 87.76, 'ADT', 'ADT read'),
                self._sp_marker(87.76, 117.1, 'Mazda', 'Mazda read'),
            ]),
        }
        monkeypatch.setattr(recut, 'db', MagicMock(
            get_episode=MagicMock(return_value=ep_row),
            get_podcast_by_slug=MagicMock(return_value=podcast_row),
            get_podcast_row=MagicMock(return_value=podcast_row),
            get_original_segments=MagicMock(return_value=[{'start': 0.0, 'end': 120.0, 'text': 'hi'}]),
            get_episode_corrections=MagicMock(return_value=[]),
            resolve_segment_actions=MagicMock(return_value={'sponsor': 'remove'}),
            get_setting=MagicMock(return_value=None),
            get_setting_bool=MagicMock(return_value=False),
            get_setting_float=MagicMock(return_value=0.0),
        ))
        monkeypatch.setattr(common, 'resolve_output_settings', lambda s, p: ({}, False))
        monkeypatch.setattr(common, 'get_min_cut_confidence', lambda: 0.80)
        monkeypatch.setattr(common, '_copy_retained_original_to_temp', lambda p: str(tmp_path / 'w.mp3'))
        monkeypatch.setattr(common, '_require_publication_owner', lambda s, e: None)
        monkeypatch.setattr(common, '_publish_status', lambda *a, **k: None)
        monkeypatch.setattr(detect, '_load_user_corrections', lambda *a, **k: ([], []))
        monkeypatch.setattr(recut, 'resolve_hold_for_review', lambda *a, **k: True)
        monkeypatch.setattr(recut, 'resolve_ad_detection_exclude_start_seconds', lambda *a, **k: 0.0)
        monkeypatch.setattr(recut, 'resolve_edge_crossfade_s', lambda *a, **k: 0.0)
        monkeypatch.setattr(recut, 'resolve_cut_edge_pause_drop_db', lambda *a, **k: None)

        with (patch.object(recut.storage, 'get_original_path', return_value=original),
              patch.object(recut.storage, 'save_combined_ads'),
              patch.object(recut.storage, 'get_applied_cuts', return_value=[]),
              patch.object(recut.storage, 'get_episode_path', return_value=tmp_path / 'out.mp3'),
              patch.object(recut, 'AudioProcessor') as ap_cls,
              patch.object(recut.shutil, 'move'),
              patch.object(publish, '_generate_assets'),
              patch.object(finalize, '_finalize_episode'),
              patch.object(cuts, '_snap_cut_edges_to_words',
                           side_effect=lambda _s, _e, ads, *a, **k: ads) as snap_mock):
            proc = ap_cls.return_value
            proc.get_audio_duration.return_value = 600.0
            proc.process_episode.return_value = (str(tmp_path / 'cut.mp3'), [])
            ok = recut._recut_episode(
                'sp-feed', 'ep-1', 'Title', 'Show', '', time.time(),
                podcast_row=podcast_row, precise_cut_edges=True,
            )

        assert ok is True
        snap_mock.assert_called_once()
        assert snap_mock.call_args.kwargs['precise_cut_edges'] is True
