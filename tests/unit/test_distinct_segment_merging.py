"""Unit tests for distinct-segment merge guards."""
from ad_detector import AdDetector
from ad_detector.boundaries import (
    deduplicate_window_ads,
    merge_ads_across_short_content_gaps,
)
from ad_validator import AdValidator, ValidationResult
from utils.markers import are_distinct_segments, same_sponsor


class TestDistinctSegmentHelpers:
    def test_promo_categories_are_interchangeable(self):
        for cat_a in ('sponsor', 'cross_promo', 'self_promo', None):
            for cat_b in ('sponsor', 'cross_promo', 'self_promo', None):
                left = {'category': cat_a, 'sponsor': 'Acme'}
                right = {'category': cat_b, 'sponsor': 'acme'}
                assert same_sponsor(left, right) is True
                assert are_distinct_segments(left, right) is False

    def test_non_promo_categories_are_distinct(self):
        assert are_distinct_segments(
            {'category': 'intro', 'sponsor': None},
            {'category': 'sponsor', 'sponsor': None},
        ) is True
        assert are_distinct_segments(
            {'category': 'interaction', 'sponsor': None},
            {'category': 'self_promo', 'sponsor': None},
        ) is True
        assert are_distinct_segments(
            {'category': 'intro', 'sponsor': None},
            {'category': 'outro', 'sponsor': None},
        ) is True

    def test_different_sponsors_are_distinct(self):
        left = {'category': 'sponsor', 'sponsor': 'BetterHelp'}
        right = {'category': 'sponsor', 'sponsor': 'Squarespace'}
        assert same_sponsor(left, right) is False
        assert are_distinct_segments(left, right) is True

    def test_unlabeled_ads_do_not_count_as_same_sponsor(self):
        assert same_sponsor({'sponsor': None}, {'sponsor': None}) is False
        assert same_sponsor({'sponsor': 'Acme'}, {'sponsor': None}) is False


class TestWindowDeduplication:
    def test_same_window_non_overlapping_ads_stay_separate(self):
        ads = [
            {'start': 100.0, 'end': 130.0, 'confidence': 0.9, '_window_idx': 0},
            {'start': 132.0, 'end': 160.0, 'confidence': 0.9, '_window_idx': 0},
        ]
        result = deduplicate_window_ads(ads)
        assert len(result) == 2
        assert all('_window_idx' not in ad for ad in result)

    def test_cross_window_same_ad_deduplicates_and_strips_window_idx(self):
        ads = [
            {'start': 580.0, 'end': 600.0, 'sponsor': 'Acme', 'category': 'sponsor',
             'confidence': 0.9, '_window_idx': 0},
            {'start': 601.0, 'end': 630.0, 'sponsor': 'Acme', 'category': 'cross_promo',
             'confidence': 0.9, '_window_idx': 1},
        ]
        result = deduplicate_window_ads(ads)
        assert len(result) == 1
        assert result[0]['start'] == 580.0
        assert result[0]['end'] == 630.0
        assert '_window_idx' not in result[0]

    def test_cross_window_distinct_sponsors_stay_separate(self):
        ads = [
            {'start': 580.0, 'end': 600.0, 'sponsor': 'BetterHelp', 'confidence': 0.9,
             '_window_idx': 0},
            {'start': 601.0, 'end': 630.0, 'sponsor': 'Squarespace', 'confidence': 0.9,
             '_window_idx': 1},
        ]
        result = deduplicate_window_ads(ads)
        assert len(result) == 2


class TestMergeDetectionResults:
    def _detector(self):
        return AdDetector('test-key')

    def test_true_overlap_still_merges(self):
        ads = [
            {'start': 100.0, 'end': 135.0, 'detection_stage': 'fingerprint',
             'sponsor': 'Acme', 'confidence': 0.95},
            {'start': 130.0, 'end': 160.0, 'detection_stage': 'claude',
             'sponsor': 'Acme', 'confidence': 0.90},
        ]
        merged = self._detector()._merge_detection_results(ads)
        assert len(merged) == 1
        assert merged[0]['start'] == 100.0
        assert merged[0]['end'] == 160.0

    def test_touching_trimmed_tail_merges_when_compatible_but_not_when_distinct(self):
        compatible = [
            {'start': 100.0, 'end': 130.0, 'detection_stage': 'text_pattern',
             'sponsor': 'Acme', 'confidence': 0.95},
            {'start': 130.0, 'end': 140.0, 'detection_stage': 'claude',
             'sponsor': None, 'confidence': 0.90},
        ]
        assert len(self._detector()._merge_detection_results(compatible)) == 1

        distinct = [
            {'start': 100.0, 'end': 130.0, 'detection_stage': 'text_pattern',
             'sponsor': 'BetterHelp', 'confidence': 0.95},
            {'start': 130.0, 'end': 160.0, 'detection_stage': 'claude',
             'sponsor': 'Squarespace', 'confidence': 0.90},
        ]
        assert len(self._detector()._merge_detection_results(distinct)) == 2

    def test_positive_gap_merges_only_same_sponsor(self):
        same = [
            {'start': 100.0, 'end': 130.0, 'detection_stage': 'claude',
             'sponsor': 'Acme', 'category': 'sponsor', 'confidence': 0.9},
            {'start': 132.0, 'end': 160.0, 'detection_stage': 'claude',
             'sponsor': 'Acme', 'category': 'self_promo', 'confidence': 0.9},
        ]
        assert len(self._detector()._merge_detection_results(same)) == 1

        unlabeled = [
            {'start': 100.0, 'end': 130.0, 'detection_stage': 'claude',
             'sponsor': None, 'confidence': 0.9},
            {'start': 132.0, 'end': 160.0, 'detection_stage': 'claude',
             'sponsor': None, 'confidence': 0.9},
        ]
        assert len(self._detector()._merge_detection_results(unlabeled)) == 2


class TestFillerGapAndValidatorMerges:
    def test_filler_gap_keeps_distinct_or_unlabeled_ads_separate(self):
        segments = [{'start': 0.0, 'end': 100.0, 'text': 'show'},
                    {'start': 200.0, 'end': 300.0, 'text': 'show'}]
        distinct = [
            {'start': 100.0, 'end': 130.0, 'sponsor': 'BetterHelp', 'confidence': 0.9},
            {'start': 135.0, 'end': 165.0, 'sponsor': 'Squarespace', 'confidence': 0.9},
        ]
        assert len(merge_ads_across_short_content_gaps(distinct, segments)) == 2

        unlabeled = [
            {'start': 100.0, 'end': 130.0, 'sponsor': None, 'confidence': 0.9},
            {'start': 135.0, 'end': 165.0, 'sponsor': None, 'confidence': 0.9},
        ]
        assert len(merge_ads_across_short_content_gaps(unlabeled, segments)) == 2

        same = [
            {'start': 100.0, 'end': 130.0, 'sponsor': 'Acme', 'category': 'sponsor',
             'confidence': 0.9},
            {'start': 135.0, 'end': 165.0, 'sponsor': 'Acme', 'category': 'cross_promo',
             'confidence': 0.9},
        ]
        merged = merge_ads_across_short_content_gaps(same, segments)
        assert len(merged) == 1
        assert merged[0]['end'] == 165.0

    def test_validator_merge_close_ads_keeps_distinct_and_unlabeled_separate(self):
        segments = [{'start': 0.0, 'end': 100.0, 'text': 'show'},
                    {'start': 200.0, 'end': 300.0, 'text': 'show'}]
        validator = AdValidator(episode_duration=600.0, segments=segments)
        distinct = [
            {'start': 100.0, 'end': 130.0, 'sponsor': 'BetterHelp', 'confidence': 0.9},
            {'start': 132.0, 'end': 160.0, 'sponsor': 'Squarespace', 'confidence': 0.9},
        ]
        assert len(validator._merge_close_ads(distinct, ValidationResult(ads=[]))) == 2

        unlabeled_silent = [
            {'start': 100.0, 'end': 130.0, 'sponsor': None, 'confidence': 0.9},
            {'start': 145.0, 'end': 175.0, 'sponsor': None, 'confidence': 0.9},
        ]
        assert len(validator._merge_close_ads(unlabeled_silent, ValidationResult(ads=[]))) == 2

        same_silent = [
            {'start': 100.0, 'end': 130.0, 'sponsor': 'Acme', 'category': 'sponsor',
             'confidence': 0.9},
            {'start': 145.0, 'end': 175.0, 'sponsor': 'Acme', 'category': 'self_promo',
             'confidence': 0.9},
        ]
        merged = validator._merge_close_ads(same_silent, ValidationResult(ads=[]))
        assert len(merged) == 1
        assert merged[0]['end'] == 175.0
