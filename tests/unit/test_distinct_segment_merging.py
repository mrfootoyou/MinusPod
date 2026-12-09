"""Unit tests for distinct-segment merge guards."""
from ad_detector import AdDetector
from ad_detector.boundaries import (
    deduplicate_window_ads,
    merge_ads_across_short_content_gaps,
)
from ad_validator import AdValidator, ValidationResult
from config import ALL_CATEGORIES, CONTENT_LIKE_CATEGORIES
from utils.markers import _category_group, are_segments_mergeable


class TestAreSegmentsMergeable:
    # `None` is considered an promo category for the purpose of mergeability
    promo_categories = {'sponsor', 'cross_promo', 'self_promo', None}

    def test_category_groups(self):
        for cat in self.promo_categories:
            assert _category_group({'category': cat}) == 'promo'
        for cat in set(ALL_CATEGORIES) - self.promo_categories:
            assert _category_group({'category': cat}) == cat

    def test_promo_categories_are_interchangeable(self):
        for cat_a in self.promo_categories:
            for cat_b in self.promo_categories:
                a = {'category': cat_a}
                b = {'category': cat_b}
                assert are_segments_mergeable(a, b) is True
                assert are_segments_mergeable(b, a) is True

    def test_content_categories_only_mergeable_with_themselves(self):
        for content_cat in CONTENT_LIKE_CATEGORIES:
            for other_cat in (*ALL_CATEGORIES, None):
                a = {'category': content_cat}
                b = {'category': other_cat}
                assert are_segments_mergeable(a, b) is (other_cat == content_cat)
                assert are_segments_mergeable(b, a) is (other_cat == content_cat)

    def test_sponsor_name_matches(self):
        acme = {'category': 'self_promo', 'sponsor': 'Acme'}
        other = {'category': 'self_promo', 'sponsor': None}
        for sponsor in ('acme', 'foo', None):
            other['sponsor'] = sponsor
            assert are_segments_mergeable(acme, other) is (sponsor in ('acme', None))
            assert are_segments_mergeable(other, acme) is (sponsor in ('acme', None))

    def test_sponsor_name_must_exist_and_match_when_require_sponsor_match(self):
        acme = {'category': 'cross_promo', 'sponsor': 'Acme'}
        other = {'category': 'cross_promo', 'sponsor': None}
        for sponsor in ('acme', 'foo', None):
            other['sponsor'] = sponsor
            assert are_segments_mergeable(acme, other, require_sponsor_match=True) is (sponsor == 'acme')
            assert are_segments_mergeable(other, acme, require_sponsor_match=True) is (sponsor == 'acme')

    def test_non_promo_markers_always_require_sponsor_match(self):
        good = {'category': 'intro', 'sponsor': None}
        other = {'category': 'intro', 'sponsor': None}
        assert are_segments_mergeable(other, good, require_sponsor_match=True) is True
        assert are_segments_mergeable(good, other, require_sponsor_match=True) is True
        other['sponsor'] = 'foo'
        assert are_segments_mergeable(other, good, require_sponsor_match=True) is False
        assert are_segments_mergeable(good, other, require_sponsor_match=True) is False


class TestWindowDeduplication:
    def test_same_window_non_overlapping_ads_stay_separate(self):
        ads = [
            {'start': 100.0, 'end': 130.0, 'confidence': 0.9, '_window_idx': 0},
            {'start': 132.0, 'end': 160.0, 'confidence': 0.9, '_window_idx': 0},
        ]
        result = deduplicate_window_ads(ads)
        assert len(result) == 2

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
