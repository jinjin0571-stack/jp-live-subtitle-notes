"""字幕覆蓋率檢查：參考字幕的每一句，在對應時間有沒有出現夠像的字幕？

只用 Python 標準函式庫，不連網路，也不呼叫任何模型。

用法：
    python3 tools/coverage_check.py reference.json words.json candidate.json \\
        --begin 0 --end 60 [--delay 0] [--threshold 0.5] [--tolerance 1.5] [--out report.json]

時間一律是影片的絕對秒數。如果待測字幕的時鐘比影片晚 N 秒，用 --delay N 扣掉。

怎麼判定：在「說話開始前 1.5 秒」到「說話結束後 1.5 秒」之間，只要有一行字幕包含
參考句一半以上的字（不看順序，重複的字分開算），就算有出現。比對前會用 NFKC 統一
全形半形、忽略大小寫，並去掉標點和空白。不會把好幾行字幕湊在一起算。

這是篩選工具，不是語意評分：換句話說可能被判成漏掉，剛好用到同樣的字也可能被判成
有出現。請先用人工看過的漏句校準門檻，再用同一個門檻比較所有版本。

說話結束時間由參考字幕的日文對齊逐詞時間得出。對不上時改用「開始後 2.5 秒」，並在
報告裡標示。歌詞（含 ♪ 或 singing=true）不列入計算。
"""

import argparse
from bisect import bisect_left
from collections import Counter
import difflib
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata


def number(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('timestamps and parameters must be finite')
    return value


def japanese(text):
    return re.sub(r'[\W_a-zA-Z0-9ー～〜…]', '', text)


def characters(text):
    return Counter(c for c in unicodedata.normalize('NFKC', text).casefold() if c.isalnum())


def overlap(reference, candidate):
    ref, cand = characters(reference), characters(candidate)
    return sum((ref & cand).values()) / sum(ref.values()) if ref else 0.0


def singing(row):
    return bool(row.get('singing')) or '♪' in (row.get('ja', '') + row.get('jp', '') + row['zh'])


def speech_spans(gold, words):
    """Preserve t_orig sequence for alignment, but never overwrite reviewed t."""
    ordered = sorted(enumerate(gold), key=lambda pair: number(pair[1].get('t_orig', pair[1]['t'])))
    stream, ends = [], []
    for word in words:
        start, end = number(word['s']), number(word['e'])
        if end < start:
            raise ValueError('DTW word ends before it starts')
        chars = japanese(word['w'])
        stream.extend(chars)
        ends.extend([end] * len(chars))
    if not stream:
        raise ValueError('DTW has no alignable Japanese characters')
    texts = [japanese(row['ja']) for _, row in ordered]
    source = ''.join(texts)
    aligned = [None] * len(source)
    for a, b, size in difflib.SequenceMatcher(None, source, ''.join(stream), autojunk=False).get_matching_blocks():
        aligned[a:a + size] = ends[b:b + size]
    known = [i for i, value in enumerate(aligned) if value is not None]
    direct = set(known)
    for i, value in enumerate(aligned):
        if value is not None or not known:
            continue
        pos = bisect_left(known, i)
        lo = known[pos - 1] if pos else None
        hi = known[pos] if pos < len(known) else None
        if lo is not None and hi is not None:
            aligned[i] = aligned[lo] + (aligned[hi] - aligned[lo]) * (i - lo) / (hi - lo)
        else:
            aligned[i] = aligned[lo if lo is not None else hi]
    starts = sorted({number(row['t']) for row in gold})
    result, base = [], 0
    for (index, row), text in zip(ordered, texts):
        start = number(row['t'])
        count = sum(i in direct for i in range(base, base + len(text)))
        tail = base + len(text) - 1
        estimated = aligned[tail] if text else None
        method = 'dtw' if tail in direct and text else 'dtw_interpolated'
        warnings = []
        if not count or estimated is None or estimated <= start:
            estimated, method = start + 2.5, 'fallback_2.5s'
            warnings.append('no_usable_dtw_end')
        if count < len(text):
            warnings.append('unmatched_japanese_characters')
        pos = bisect_left(starts, start) + 1
        if pos < len(starts) and estimated > starts[pos]:
            estimated = starts[pos]
            warnings.append('end_capped_at_next_gold_start')
        result.append(dict(index=index, start=start, end=estimated, ja=row['ja'], zh=row['zh'],
                           singing=singing(row), timingSource=method, timingWarnings=warnings,
                           alignedCharacters=count, japaneseCharacters=len(text)))
        base += len(text)
    return sorted(result, key=lambda row: (row['start'], row['index']))


def candidate_rows(data, delay=0):
    """Return visible versions, without retroactively applying replacement text."""
    delay = number(delay)
    rows = []

    def add(row, start, end, source):
        start, end = number(start) - delay, number(end) - delay
        if end < start:
            raise ValueError('candidate ends before it starts')
        if row.get('displayed') is False or singing(row) or not row['zh'].strip():
            return None
        item = dict(id=row.get('id'), start=start, end=end, zh=row['zh'],
                    jp=row.get('jp', row.get('ja', '')), source=source)
        rows.append(item)
        return item

    if isinstance(data, list):
        for row in data:
            add(row, row['t'], row.get('end', row['t']), 'gold_onset')
        kind = 'gold_onsets'
    elif 'screens' in data:
        # Never combine different on-screen rows to manufacture a matching line.
        for screen in data['screens']:
            for row in screen['rows']:
                add(row, screen['start'], screen['end'], 'screen')
        kind = 'screens'
    else:
        active = {}
        for event in sorted((e for e in data['events'] if e['type'] in ('line', 'replace')),
                            key=lambda e: number(e['at'])):
            old = active.get(event['id'])
            if event['type'] == 'replace' and old is None:
                continue
            if old is not None:
                old['end'] = min(old['end'], number(event['at']) - delay)
            # Replacements lacking end inherit the prior visibility end.
            end = event.get('end', (old.get('_originalEnd', old['end']) + delay)
                            if old is not None else event['at'])
            if event['type'] == 'replace' and number(end) <= number(event['at']):
                continue
            item = add(event, event['at'], end, 'event_' + event['type'])
            if item is not None:
                item['_originalEnd'] = item['end']
            active[event['id']] = item
        kind = 'events'
    for row in rows:
        row.pop('_originalEnd', None)
    return sorted(rows, key=lambda row: row['start']), kind


def union_seconds(intervals):
    total, previous = 0.0, -math.inf
    for start, end in sorted(intervals):
        total += max(0.0, end - max(start, previous))
        previous = max(previous, end)
    return total


def check(gold, words, candidate, begin, end, *, delay=0, threshold=0.5, tolerance=1.5):
    begin, end, delay, threshold, tolerance = map(number, (begin, end, delay, threshold, tolerance))
    if not (0 <= begin < end and 0 < threshold <= 1 and tolerance >= 0):
        raise ValueError('require 0 <= begin < end, 0 < threshold <= 1, tolerance >= 0')
    spans = speech_spans(gold, words)
    candidates, kind = candidate_rows(candidate, delay)
    lines, ignored = [], []
    for span in spans:
        if not (span['start'] < end and span['end'] > begin):
            continue
        if span['singing']:
            ignored.append(span['index'])
            continue
        start, finish = max(begin, span['start']), min(end, span['end'])
        low, high = start - tolerance, finish + tolerance
        nearby = []
        for row in candidates:
            gap = max(low - row['end'], row['start'] - high, 0)
            if gap > 5:
                continue
            nearby.append(dict(row, overlap=overlap(span['zh'], row['zh']),
                               withinTolerance=gap == 0, gapSeconds=gap))
        eligible = [row for row in nearby if row['withinTolerance']]
        best = max(eligible, key=lambda row: row['overlap'], default=None)
        matched = best is not None and best['overlap'] >= threshold
        reason = 'matched' if matched else ('text_below_threshold' if eligible else 'no_subtitle_in_time')
        # Deduplicate adjacent screen slices in the human inspection context.
        context, seen = [], set()
        for row in sorted(nearby, key=lambda row: (row['gapSeconds'], -row['overlap'], row['start'])):
            key = (str(row['id']), row['zh'])
            if key not in seen:
                context.append(row)
                seen.add(key)
            if len(context) == 5:
                break
        lines.append(dict(span, evaluatedStart=start, evaluatedEnd=finish,
                          speechSeconds=finish - start, matched=matched, reason=reason,
                          bestOverlap=best['overlap'] if best else 0, bestCandidate=best,
                          nearbyCandidates=context))
    missing = [row for row in lines if not row['matched']]
    total = union_seconds((row['evaluatedStart'], row['evaluatedEnd']) for row in lines)
    lost = union_seconds((row['evaluatedStart'], row['evaluatedEnd']) for row in missing)
    summary = dict(totalLines=len(lines), matchedLines=len(lines) - len(missing), missingLines=len(missing),
                   missingLineRatio=len(missing) / len(lines) if lines else None,
                   speechSeconds=round(total, 3), missingSpeechSeconds=round(lost, 3),
                   missingSpeechRatio=lost / total if total else None, ignoredSingingLines=len(ignored),
                   fallbackTimingLines=sum(row['timingSource'] == 'fallback_2.5s' for row in lines),
                   interpolatedTimingLines=sum(row['timingSource'] == 'dtw_interpolated' for row in lines),
                   emptyReferenceTextLines=sum(not characters(row['zh']) for row in lines), cloudCalls=0)
    return dict(schemaVersion=1, summary=summary,
                parameters=dict(begin=begin, end=end, delay=delay, threshold=threshold, tolerance=tolerance,
                                candidateFormat=kind, characterMetric='multiset_recall',
                                candidateMetadataDelay=candidate.get('delay') if isinstance(candidate, dict) else None),
                ignoredSingingIndices=ignored, missing=missing, lines=lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('gold', type=Path)
    parser.add_argument('words', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--begin', required=True, type=float)
    parser.add_argument('--end', required=True, type=float)
    parser.add_argument('--delay', type=float, default=0, help='待測字幕的時鐘要扣掉幾秒（預設 0）')
    parser.add_argument('--threshold', type=float, default=0.5, help='至少要出現參考句多少比例的字（預設 0.5）')
    parser.add_argument('--tolerance', type=float, default=1.5, help='前後各放寬幾秒（預設 1.5）')
    parser.add_argument('--out', type=Path, help='報告路徑（預設寫在目前資料夾）')
    args = parser.parse_args()
    try:
        paths = (args.gold, args.words, args.candidate)
        raw = [path.read_bytes() for path in paths]
        report = check(*(json.loads(value) for value in raw), args.begin, args.end,
                       delay=args.delay, threshold=args.threshold, tolerance=args.tolerance)
        report['inputs'] = {key: dict(name=path.name, sha256=hashlib.sha256(value).hexdigest())
                            for key, path, value in zip(('gold', 'words', 'candidate'), paths, raw)}
        output = args.out or Path(
            f'coverage-{args.candidate.stem}-{args.begin:g}-{args.end:g}.json')
        if output.resolve() in {path.resolve() for path in paths}:
            raise ValueError('output must not overwrite an input')
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print(json.dumps(dict(report['summary'], output=str(output)), ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
