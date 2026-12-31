"""Word-gap snap: reviewer locks, the move cap and cuts facing each other."""
from tests.app_bootstrap import bootstrap

bootstrap('word_snap_safety_test_')

from ad_detector import silence_boundary_snap as snap
from main_app.pipeline import cuts
from tests.unit.word_snap_test_utils import _flat, _segments, _words

TUNABLES = {'noise_db': -50.0, 'min_duration_seconds': 0.3, 'max_distance_seconds': 2.0}


def test_reviewer_locked_start_is_not_widened_or_relocked():
    words = _segments(_words(('one.', 99.0, 99.4), ('two', 100.6, 101.2), ('three', 101.3, 101.8)))
    ad = {'start': 100.9, 'end': 160.0, 'reviewer_locked_start': 100.9}
    snap.snap_ad_boundaries_to_silence(
        [ad], [], 2.0, 0.3, word_segments=words, energy_reader=_flat([(99.45, 100.55)]),
        neighbours=[], duration=4000.0)
    assert ad['start'] == 100.9 and ad['reviewer_locked_start'] == 100.9


def test_word_gap_fallback_respects_the_silence_snap_distance():
    words = _segments(_words(('one.', 98.0, 99.4), ('two', 99.5, 100.5), ('three', 100.6, 101.0)))
    ad = {'start': 100.0, 'end': 160.0}
    snap.snap_ad_boundaries_to_silence(
        [ad], [], 0.3, 0.3, word_segments=words, energy_reader=_flat([]),
        neighbours=[], duration=4000.0)
    assert ad['start'] == 100.0


def test_cuts_snapped_toward_each_other_keep_the_merge_gap():
    segments = _segments(_words(('alpha', 99.8, 100.4), ('beta', 101.8, 102.3), ('gamma', 102.4, 102.9)))
    first, second = {'start': 50.0, 'end': 100.0}, {'start': 102.0, 'end': 160.0}
    out = cuts._snap_cut_edges_to_words(
        'slug', 'ep', [first, second], None, segments, None, 4000.0,
        silence_spans=[{'start': 100.9, 'end': 101.5, 'duration': 0.6}],
        silence_tunables=TUNABLES, precise_cut_edges=True)
    assert out[1]['start'] - out[0]['end'] >= 1.0


def test_settled_open_edge_marker_stays_at_the_accepted_cut(monkeypatch):
    monkeypatch.setattr(cuts.storage, 'save_combined_ads', lambda *a: None)
    segments = _segments(_words(('one.', 98.0, 99.4), ('two', 99.5, 100.5), ('three', 100.6, 101.0)))
    accepted = {'start': 40.0, 'end': 100.0}
    settled = {'start': 100.0, 'end': 160.0, 'detection_stage': 'text_pattern'}
    out = cuts._snap_cut_edges_to_words(
        'slug', 'ep', [accepted, settled], [accepted, settled], segments, None, 4000.0,
        silence_spans=[{'start': 99.45, 'end': 99.95, 'duration': 0.5}],
        silence_tunables=TUNABLES, precise_cut_edges=True)
    assert out[1]['start'] >= out[0]['end']


def test_contiguous_block_snaps_only_outer_edges_and_skips_internal_reads(monkeypatch):
    monkeypatch.setattr(cuts.storage, 'save_combined_ads', lambda *a: None)
    segments = _segments(_words(
        ('prev.', 53.6, 54.0), ('ad1', 54.8, 55.2),
        ('end1.', 87.0, 87.4), ('ad2', 88.2, 88.6),
        ('end2.', 116.4, 116.8), ('ad3', 117.5, 118.0),
        ('end3.', 149.4, 149.8), ('back', 150.6, 151.0),
    ))
    reads = []
    base = _flat([(54.05, 54.75), (87.45, 88.15), (116.85, 117.45), (149.85, 150.55)])

    def reader(lo, hi):
        reads.append((lo, hi))
        return base(lo, hi)

    ad_a = {'start': 54.8, 'end': 87.76, 'action_applied': 'remove'}
    ad_b = {'start': 87.76, 'end': 117.1, 'action_applied': 'remove', 'edge_pause_s': {'start': 0.2, 'end': 0.2}}
    ad_c = {'start': 117.1, 'end': 149.75, 'action_applied': 'remove'}
    masters = [ad_a, ad_b, ad_c]

    out = cuts._snap_cut_edges_to_words(
        'slug', 'ep', masters, masters, segments, None, 4000.0,
        energy_reader=reader, silence_tunables=TUNABLES, precise_cut_edges=True)

    assert out[0]['start'] < 54.8
    assert out[2]['end'] > 149.75
    assert (out[0]['end'], out[1]['start'], out[1]['end'], out[2]['start']) == (87.76, 87.76, 117.1, 117.1)
    assert 'edge_pause_s' not in out[1]
    assert 'edge_pause_s' not in masters[1]
    assert all(not (lo <= 87.76 <= hi or lo <= 117.1 <= hi) for lo, hi in reads)


def test_keep_barrier_or_action_mismatch_snaps_facing_edges(monkeypatch):
    monkeypatch.setattr(cuts.storage, 'save_combined_ads', lambda *a: None)
    segments = _segments(_words(
        ('a.', 99.0, 99.4), ('b', 100.0, 100.3), ('c.', 100.5, 100.8), ('d', 101.45, 101.9),
    ))
    reader = _flat([(99.45, 99.95), (100.9, 101.4)])

    # Non-cut marker in the <1.0s gap keeps them as separate blocks.
    first = {'start': 50.0, 'end': 100.0, 'action_applied': 'remove'}
    kept = {'start': 100.1, 'end': 100.7, 'action_applied': 'keep'}
    second = {'start': 100.8, 'end': 160.0, 'action_applied': 'remove'}
    out = cuts._snap_cut_edges_to_words(
        'slug', 'ep', [first, second], [first, kept, second], segments, None, 4000.0,
        energy_reader=reader, silence_tunables=TUNABLES, precise_cut_edges=True)
    assert out[0]['end'] != 100.0 and out[1]['start'] != 100.8

    # Mismatched beep vs remove keeps them as separate blocks even without a barrier.
    rm_cut = {'start': 50.0, 'end': 100.0, 'action_applied': 'remove'}
    bp_cut = {'start': 100.8, 'end': 160.0, 'action_applied': 'beep'}
    out2 = cuts._snap_cut_edges_to_words(
        'slug', 'ep', [rm_cut, bp_cut], [rm_cut, bp_cut], segments, None, 4000.0,
        energy_reader=reader, silence_tunables=TUNABLES, precise_cut_edges=True)
    assert out2[0]['end'] != 100.0 and out2[1]['start'] != 100.8
