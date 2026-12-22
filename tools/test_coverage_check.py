"""離線測試。執行：python3 -m unittest discover -s tools -v"""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from coverage_check import candidate_rows, check, main, overlap, speech_spans


class CoverageCheckTests(unittest.TestCase):
    def setUp(self):
        self.gold = [dict(t=10, ja='猫だ', zh='這是貓'), dict(t=20, ja='犬だ', zh='這是狗')]
        self.words = [dict(w='猫だ', s=10, e=12), dict(w='犬だ', s=20, e=23)]

    def score(self, events, **options):
        return check(self.gold, self.words, dict(events=events), 0, 30, **options)

    def test_gold_identity_and_deleted_line_seconds(self):
        result = check(self.gold, self.words, self.gold, 0, 30)
        self.assertEqual(result['summary']['missingLines'], 0)
        result = self.score([dict(type='line', id=1, at=10, end=12, zh='這是貓')], threshold=1)
        self.assertEqual(result['summary']['missingLines'], 1)
        self.assertEqual(result['summary']['missingSpeechSeconds'], 3)
        self.assertEqual(result['summary']['missingSpeechRatio'], 3 / 5)

    def test_time_tolerance_and_existing_visible_interval(self):
        for at, end, expected in [(8.5, 8.5, True), (13.5, 13.5, True),
                                  (13.501, 14, False), (0, 8.5, True), (0, 8.49, False)]:
            with self.subTest(at=at, end=end):
                result = self.score([dict(type='line', id=1, at=at, end=end, zh='這是貓')])
                self.assertEqual(result['lines'][0]['matched'], expected)

    def test_content_and_time_both_required(self):
        result = self.score([dict(type='line', id=1, at=10, end=12, zh='完全錯誤'),
                             dict(type='line', id=2, at=40, end=45, zh='這是貓')])
        self.assertFalse(result['lines'][0]['matched'])
        self.assertEqual(result['lines'][0]['reason'], 'text_below_threshold')
        self.assertEqual(result['lines'][1]['reason'], 'no_subtitle_in_time')

    def test_multiset_and_normalization(self):
        self.assertEqual(overlap('貓貓貓狗', '貓'), .25)
        self.assertEqual(overlap('Ｎｅｋｏ！　１２Ｐ だよ～', 'neko12pだよ'), 1)
        self.assertEqual(overlap('！？', '！？'), 0)

    def test_threshold_and_no_aggregation_across_rows(self):
        events = [dict(type='line', id=1, at=10, zh='貓'), dict(type='line', id=2, at=10, zh='這是')]
        self.assertTrue(self.score(events, threshold=2/3)['lines'][0]['matched'])
        self.assertFalse(self.score(events, threshold=.7)['lines'][0]['matched'])

    def test_singing_and_hidden_candidates(self):
        self.gold.append(dict(t=25, ja='♪', zh='♪ 唱歌'))
        result = self.score([dict(type='line', id=1, at=10, zh='這是貓', displayed=False),
                             dict(type='line', id=2, at=20, zh='♪ 這是狗')])
        self.assertEqual(result['summary']['totalLines'], 2)
        self.assertEqual(result['summary']['missingLines'], 2)
        self.assertEqual(result['summary']['ignoredSingingLines'], 1)

    def test_explicit_delay_and_no_metadata_double_shift(self):
        event = dict(type='line', id=1, at=20, end=22, zh='這是貓')
        self.assertFalse(self.score([event])['lines'][0]['matched'])
        self.assertTrue(self.score([event], delay=10)['lines'][0]['matched'])
        data = dict(delay=10, events=[dict(event, at=10, end=12)])
        self.assertTrue(check(self.gold, self.words, data, 0, 30)['lines'][0]['matched'])

    def test_screens_are_authoritative_and_separate_rows(self):
        data = dict(events=[dict(type='line', id=1, at=10, end=12, zh='這是貓')], screens=[])
        self.assertEqual(check(self.gold, self.words, data, 0, 30)['summary']['missingLines'], 2)
        data['screens'] = [dict(start=10, end=12, rows=[dict(id=1, zh='這是'), dict(id=2, zh='貓')])]
        result = check(self.gold, self.words, data, 0, 30, threshold=.7)
        self.assertFalse(result['lines'][0]['matched'])
        data['screens'][0]['rows'] = [dict(id=1, zh='這是貓')]
        self.assertTrue(check(self.gold, self.words, data, 0, 30)['lines'][0]['matched'])

    def test_replace_is_not_backdated_and_expired_replace_does_not_show(self):
        data = dict(events=[dict(type='line', id=1, at=10, end=12, zh='錯誤'),
                            dict(type='replace', id=1, at=11, zh='這是貓'),
                            dict(type='replace', id=1, at=20, zh='這是狗')])
        rows, _ = candidate_rows(data)
        self.assertEqual([(r['start'], r['end'], r['zh']) for r in rows],
                         [(10, 11, '錯誤'), (11, 12, '這是貓')])
        result = check(self.gold, self.words, data, 10, 10.5, tolerance=0)
        self.assertFalse(result['lines'][0]['matched'])

    def test_global_alignment_preserves_repeated_phrase_times(self):
        gold = [dict(t=10, ja='猫犬', zh='甲'), dict(t=20, ja='鳥猫', zh='乙')]
        words = [dict(w='猫犬', s=10, e=12), dict(w='鳥猫', s=20, e=22)]
        spans = speech_spans(gold, words)
        self.assertEqual([r['end'] for r in spans], [12, 22])
        self.assertTrue(all(r['timingSource'] == 'dtw' for r in spans))

    def test_interpolation_capping_and_fallback_are_visible(self):
        gold = [dict(t=10, ja='猫未知', zh='貓'), dict(t=15, ja='犬', zh='狗'),
                dict(t=25, ja='鳥', zh='鳥')]
        spans = speech_spans(gold, [dict(w='猫', s=10, e=12), dict(w='犬', s=20, e=22)])
        self.assertEqual(spans[0]['end'], 15)
        self.assertEqual(spans[0]['timingSource'], 'dtw_interpolated')
        self.assertIn('end_capped_at_next_gold_start', spans[0]['timingWarnings'])
        self.assertEqual(spans[2]['timingSource'], 'fallback_2.5s')
        self.assertEqual(spans[2]['end'], 27.5)

    def test_range_clipping_empty_range_and_overlapping_gold_seconds(self):
        result = check(self.gold, self.words, [], 11, 21)
        self.assertEqual(result['summary']['speechSeconds'], 2)
        self.assertEqual(result['summary']['missingSpeechSeconds'], 2)
        empty = check(self.gold, self.words, [], 30, 40)
        self.assertIsNone(empty['summary']['missingLineRatio'])
        self.assertIsNone(empty['summary']['missingSpeechRatio'])
        duplicate = check([self.gold[0], dict(self.gold[1], t=10)],
                          [self.words[0], dict(self.words[1], s=10, e=13)], [], 0, 30)
        self.assertEqual(duplicate['summary']['speechSeconds'], 3)

    def test_invalid_inputs_fail_instead_of_silently_passing(self):
        for options in [dict(threshold=0), dict(threshold=1.1), dict(delay=float('nan')),
                        dict(tolerance=-1)]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.score([], **options)
        with self.assertRaises(ValueError):
            check(self.gold, [], [], 0, 30)
        with self.assertRaises(ValueError):
            candidate_rows(dict(events=[dict(type='line', id=1, at=12, end=10, zh='貓')]))

    def test_cli_writes_json_and_protects_input(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            gold, words, cand, out = [directory / name for name in ('gold.json', 'words.json', 'cand.json', 'out.json')]
            for path, data in [(gold, self.gold), (words, self.words), (cand, self.gold)]:
                path.write_text(json.dumps(data), encoding='utf-8')
            args = ['coverage_check.py', str(gold), str(words), str(cand), '--begin', '0', '--end', '30', '--out']
            with patch('sys.argv', args + [str(out)]), contextlib.redirect_stdout(io.StringIO()):
                main()
            report = json.loads(out.read_text())
            self.assertEqual(report['summary']['missingLines'], 0)
            self.assertEqual(len(report['inputs']['gold']['sha256']), 64)
            self.assertEqual(report['inputs']['gold']['name'], 'gold.json')
            before = gold.read_bytes()
            with patch('sys.argv', args + [str(gold)]), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main()
            self.assertEqual(gold.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
