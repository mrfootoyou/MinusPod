import { Fragment, memo, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Search, X } from 'lucide-react';
import { useQuery } from '@tanstack/react-query';
import { getFinalSegments, getOriginalSegments, getOriginalTranscript, type OriginalSegment, type TranscriptSpeaker } from '../api/feeds';
import type { AdSegment, EpisodeDetail } from '../api/types';
import { ApiError, getErrorMessage } from '../api/client';
import Checkbox from './Checkbox';
import { SkeletonRows } from './Skeleton';
import { formatTimestamp } from '../utils/format';
import { parseTimeInput } from '../utils/adReviewHelpers';
import { usePagedList } from '../hooks/usePagedList';
import { useUiPref } from '../utils/uiPrefs';
import { useTransientState } from '../hooks/useTransientState';
import SegmentedToggle from './SegmentedToggle';
import { groupParagraphs } from '../utils/transcriptParagraphs';
import { btnBase, btnGhost, touchTarget } from './buttonStyles';
import { focusRing, inputBase, invalidField, selectBase, filterLabel, filterControl } from './fieldStyles';
import { badgeBase, tint } from './badgeStyles';
import { segmentCategoryLabel } from '../utils/segmentCategory';

type Source = 'original' | 'processed';

const VIEW_OPTIONS = [
  { value: 'paragraphs', label: 'Paragraphs' },
  { value: 'lines', label: 'Lines' },
] as const;

const CONTEXT_OPTIONS = [
  { value: 0, label: 'None' },
  { value: 1, label: '1' },
  { value: 3, label: '3' },
] as const;
const FLASH_MS = 1500;

interface Flash {
  seg: OriginalSegment;
  block: 'start' | 'center';
}

interface Props {
  slug: string;
  episodeId: string;
  episode: EpisodeDetail;
  // Second to scroll to and flash once the segments load, from a search result link.
  focusTime?: number;
}

function adFor(seg: OriginalSegment, markers: AdSegment[]): AdSegment | undefined {
  return markers.find((m) => seg.end > m.start && seg.start < m.end);
}

function adBadgeLabel(ad: AdSegment): string {
  const sponsor = ad.sponsor?.trim();
  if (sponsor) return sponsor;
  if (ad.category && ad.category !== 'sponsor') return segmentCategoryLabel(ad.category);
  return 'Ad';
}

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

// Case-insensitive regex on `text` itself: toLowerCase+indexOf drifts on chars whose lowercase form changes length (e.g. Turkish 'I').
function Highlight({ text, re }: { text: string; re: RegExp | null }) {
  if (!re) return <>{text}</>;
  const parts: React.ReactNode[] = [];
  let from = 0;
  for (const m of text.matchAll(re)) {
    parts.push(text.slice(from, m.index), <mark key={m.index}>{m[0]}</mark>);
    from = m.index + m[0].length;
  }
  parts.push(text.slice(from));
  return <>{parts}</>;
}

const rowBg = (flashed: boolean, inAd: boolean) =>
  flashed ? 'bg-primary/20' : inAd ? 'bg-destructive/10' : 'bg-transparent';

const mutedClass = (seg: OriginalSegment, matchSet: Set<OriginalSegment>, neighbours: number) =>
  neighbours > 0 && !matchSet.has(seg) ? 'text-muted-foreground' : '';

interface SpeakerHue {
  badge: string;
  outlineText: string;
  railColor: string;
  cssColor: string;
  pillBorder: string;
  outlineBorder: string;
  text: string;
  ring: string;
}

interface SpeakerStyle {
  chip: string;
  rail: string;
  pill: string;
  text: string;
  ring: string;
}

const HATCH_FILL =
  'bg-[repeating-linear-gradient(-45deg,color-mix(in_srgb,var(--spk)_18%,transparent)_0_3px,transparent_3px_6px)]';
const HATCH_ROW_RAIL =
  "relative border-l-transparent before:content-[''] before:absolute before:inset-y-0 before:-left-1 before:w-1 before:opacity-80 before:bg-[repeating-linear-gradient(-45deg,var(--spk)_0_2px,transparent_2px_5px)]";
const HATCH_CHIP_RAIL =
  "relative overflow-hidden pl-3 before:content-[''] before:absolute before:inset-y-0 before:left-0 before:w-1 before:opacity-85 before:bg-[repeating-linear-gradient(-45deg,var(--spk)_0_2px,transparent_2px_5px)]";
const TICK_ROW_RAIL =
  "relative border-l-transparent before:content-[''] before:absolute before:inset-y-0 before:-left-1 before:w-1 before:opacity-70 before:bg-[repeating-linear-gradient(0deg,var(--spk)_0_2px,transparent_2px_6px)]";
const TICK_CHIP_RAIL =
  "relative overflow-hidden pl-3 before:content-[''] before:absolute before:inset-y-0 before:left-0 before:w-1 before:opacity-75 before:bg-[repeating-linear-gradient(0deg,var(--spk)_0_2px,transparent_2px_6px)]";

// Excludes `destructive` (ads), `c-pink` (too close to ad red), theme-dependent `primary`
// (collides with a fixed hue depending on the active theme), and `neutral` (too close to
// unassigned rows). S0 and S1 lead with opposite hues (cool blue vs warm amber), and every
// adjacent pair in S0..S6 stays well separated on the color wheel.
const SPEAKER_HUES: readonly SpeakerHue[] = [
  {
    badge: tint.blue,
    outlineText: 'text-c-blue-on-tint',
    railColor: 'border-l-c-blue',
    cssColor: '[--spk:hsl(var(--c-blue))]',
    pillBorder: 'border-c-blue/40',
    outlineBorder: 'border-c-blue/60',
    text: 'text-c-blue-on-tint',
    ring: 'ring-c-blue',
  },
  {
    badge: tint.warning,
    outlineText: 'text-warning-on-tint',
    railColor: 'border-l-warning',
    cssColor: '[--spk:hsl(var(--warning))]',
    pillBorder: 'border-warning/40',
    outlineBorder: 'border-warning/60',
    text: 'text-warning-on-tint',
    ring: 'ring-warning',
  },
  {
    badge: tint.purple,
    outlineText: 'text-c-purple-on-tint',
    railColor: 'border-l-c-purple',
    cssColor: '[--spk:hsl(var(--c-purple))]',
    pillBorder: 'border-c-purple/40',
    outlineBorder: 'border-c-purple/60',
    text: 'text-c-purple-on-tint',
    ring: 'ring-c-purple',
  },
  {
    badge: tint.teal,
    outlineText: 'text-c-teal-on-tint',
    railColor: 'border-l-c-teal',
    cssColor: '[--spk:hsl(var(--c-teal))]',
    pillBorder: 'border-c-teal/40',
    outlineBorder: 'border-c-teal/60',
    text: 'text-c-teal-on-tint',
    ring: 'ring-c-teal',
  },
  {
    badge: 'bg-lime-500/20 text-lime-900 dark:bg-lime-400/20 dark:text-lime-200',
    outlineText: 'text-lime-900 dark:text-lime-200',
    railColor: 'border-l-lime-600 dark:border-l-lime-400',
    cssColor: '[--spk:#65a30d] dark:[--spk:#a3e635]',
    pillBorder: 'border-lime-600/40 dark:border-lime-400/40',
    outlineBorder: 'border-lime-600/60 dark:border-lime-400/60',
    text: 'text-lime-950 dark:text-lime-100',
    ring: 'ring-lime-600 dark:ring-lime-400',
  },
  {
    badge: 'bg-indigo-500/20 text-indigo-900 dark:bg-indigo-400/20 dark:text-indigo-200',
    outlineText: 'text-indigo-900 dark:text-indigo-200',
    railColor: 'border-l-indigo-600 dark:border-l-indigo-400',
    cssColor: '[--spk:#4f46e5] dark:[--spk:#818cf8]',
    pillBorder: 'border-indigo-600/40 dark:border-indigo-400/40',
    outlineBorder: 'border-indigo-600/60 dark:border-indigo-400/60',
    text: 'text-indigo-950 dark:text-indigo-100',
    ring: 'ring-indigo-600 dark:ring-indigo-400',
  },
  {
    badge: tint.success,
    outlineText: 'text-success-on-tint',
    railColor: 'border-l-success',
    cssColor: '[--spk:hsl(var(--success))]',
    pillBorder: 'border-success/40',
    outlineBorder: 'border-success/60',
    text: 'text-success-on-tint',
    ring: 'ring-success',
  },
];

const FALLBACK_SPEAKER_STYLE: SpeakerStyle = {
  chip: `${tint.neutral} border border-transparent border-l-4 border-l-border`,
  rail: 'border-l-border',
  pill: `${tint.neutral} border-border`,
  text: 'text-foreground',
  ring: 'ring-border',
};

const timestampPillTone = (spkStyle: SpeakerStyle | null) =>
  spkStyle ? spkStyle.pill : 'text-muted-foreground bg-secondary/40 border-border';

function styleForSpeakerIndex(index: number): SpeakerStyle {
  const cycle = Math.floor(index / SPEAKER_HUES.length);
  // Offset overflow cycles by +2 so primary host hues (blue/amber) stay untouched through S11.
  const hue = cycle === 0
    ? SPEAKER_HUES[index]
    : SPEAKER_HUES[(index + 2) % SPEAKER_HUES.length];

  if (cycle === 0) {
    return {
      chip: `${hue.badge} border border-transparent border-l-4 ${hue.railColor}`,
      rail: hue.railColor,
      pill: `${hue.badge} ${hue.pillBorder}`,
      text: hue.text,
      ring: hue.ring,
    };
  }

  if (cycle === 1) {
    return {
      chip: `${hue.cssColor} ${HATCH_FILL} ${hue.outlineText} border ${hue.outlineBorder} ${HATCH_CHIP_RAIL}`,
      rail: `${hue.cssColor} ${HATCH_ROW_RAIL}`,
      pill: `${hue.cssColor} ${HATCH_FILL} ${hue.outlineText} ${hue.outlineBorder}`,
      text: hue.text,
      ring: hue.ring,
    };
  }

  return {
    chip: `${hue.cssColor} bg-transparent ${hue.outlineText} border ${hue.outlineBorder} ${TICK_CHIP_RAIL}`,
    rail: `${hue.cssColor} ${TICK_ROW_RAIL}`,
    pill: `${hue.cssColor} bg-transparent ${hue.outlineText} ${hue.outlineBorder}`,
    text: hue.text,
    ring: hue.ring,
  };
}

type RenderBlock<T> =
  | { kind: 'item'; row: number; item: T }
  | { kind: 'ad-group'; ad: AdSegment; items: { row: number; item: T }[] };

function groupByAd<T>(
  items: readonly T[],
  adOf: (item: T) => AdSegment | undefined,
): RenderBlock<T>[] {
  const blocks: RenderBlock<T>[] = [];
  items.forEach((item, row) => {
    const ad = adOf(item);
    if (!ad) {
      blocks.push({ kind: 'item', row, item });
      return;
    }
    const prev = blocks[blocks.length - 1];
    if (prev && prev.kind === 'ad-group' && prev.ad === ad) {
      prev.items.push({ row, item });
    } else {
      blocks.push({ kind: 'ad-group', ad, items: [{ row, item }] });
    }
  });
  return blocks;
}

function AdGroupBlock({
  ad,
  listSpacing,
  children,
}: {
  ad: AdSegment;
  listSpacing: string;
  children: React.ReactNode;
}) {
  return (
    <li role="presentation" className="list-none my-1.5">
      <div
        data-ad-group=""
        className="rounded ring-1 ring-destructive/45 border-r-4 border-r-destructive"
      >
        <div className="flex items-center justify-between gap-2 bg-destructive/15 text-destructive-on-tint border-b border-destructive/30 px-2.5 py-1 text-xs font-medium rounded-tl">
          <span data-ad-label="" className="truncate">
            {adBadgeLabel(ad)}
          </span>
          <span className="shrink-0 font-mono tabular-nums opacity-80">
            {formatTimestamp(ad.start)} – {formatTimestamp(ad.end)}
          </span>
        </div>
        <ol className={listSpacing}>{children}</ol>
      </div>
    </li>
  );
}

interface RowProps {
  row: number;
  matchSet: Set<OriginalSegment>;
  neighbours: number;
  re: RegExp | null;
  flashed: boolean;
  // Whether this row is inside a highlighted ad block.
  inAd: boolean;
  // Speaker badge/rail palette map, or null when speaker annotations are off.
  speakerStyles: Map<string, SpeakerStyle> | null;
  onJump: ((seg: OriginalSegment) => void) | null;
}

function JumpButton({ seg, onJump, className }: { seg: OriginalSegment; onJump: (seg: OriginalSegment) => void; className: string }) {
  return (
    <button
      type="button"
      onClick={() => onJump(seg)}
      aria-label={`Show in transcript, match at ${formatTimestamp(seg.start)}`}
      className={`${btnBase} ${btnGhost} ${touchTarget} shrink-0 self-start max-sm:justify-start ${className}`}
    >
      Show in transcript
    </button>
  );
}

const ParagraphRow = memo(function ParagraphRow({
  para, row, matchSet, neighbours, re, flashed, inAd, speakerStyles, onJump,
}: RowProps & { para: { start: number; members: OriginalSegment[] } }) {
  const paraSpeaker = speakerStyles ? (para.members[0]?.speaker ?? null) : null;
  const spkStyle = paraSpeaker ? (speakerStyles!.get(paraSpeaker) ?? FALLBACK_SPEAKER_STYLE) : null;
  const hit = onJump ? para.members.find((seg) => matchSet.has(seg)) : undefined;
  return (
    <li
      data-row={row}
      data-speaker={paraSpeaker ?? undefined}
      className={`flex flex-wrap sm:flex-nowrap gap-3 border-l-4 pl-3 pr-3 py-1 transition-colors duration-500 ${
        spkStyle ? spkStyle.rail : 'border-l-transparent'
      } ${rowBg(flashed, inAd)}`}
    >
      <span
        title={paraSpeaker ? `Speaker ${paraSpeaker}` : undefined}
        className={`shrink-0 self-start font-mono text-xs tabular-nums border px-1.5 py-0.5 rounded mt-0.5 ${timestampPillTone(spkStyle)}`}
      >
        {formatTimestamp(para.start)}
      </span>
      <span className="min-w-0 flex-1 break-words leading-relaxed">
        {para.members.map((seg, j) => (
          <Fragment key={`${seg.start}-${j}`}>
            {j > 0 && ' '}
            <span className={mutedClass(seg, matchSet, neighbours) || (spkStyle ? spkStyle.text : '') || undefined}>
              <Highlight text={seg.text.trim()} re={re} />
            </span>
          </Fragment>
        ))}
      </span>
      {hit && onJump && <JumpButton seg={hit} onJump={onJump} className="max-sm:ml-[4.75rem] max-sm:basis-[calc(100%-4.75rem)]" />}
    </li>
  );
});

const LineRow = memo(function LineRow({
  seg, row, matchSet, neighbours, re, flashed, inAd, speakerStyles, onJump,
}: RowProps & { seg: OriginalSegment }) {
  const spk = speakerStyles && seg.speaker ? seg.speaker : null;
  const spkStyle = spk ? (speakerStyles!.get(spk) ?? FALLBACK_SPEAKER_STYLE) : null;
  return (
    <li
      data-row={row}
      data-speaker={spk ?? undefined}
      className={`flex flex-wrap sm:flex-nowrap gap-3 border-l-4 pl-3 pr-3 py-1 transition-colors duration-500 ${
        spkStyle ? spkStyle.rail : 'border-l-transparent'
      } ${rowBg(flashed, inAd)}`}
    >
      <span
        title={spk ? `Speaker ${spk}` : undefined}
        className={`shrink-0 self-start font-mono text-xs tabular-nums border px-1.5 py-0.5 rounded mt-0.5 ${timestampPillTone(spkStyle)}`}
      >
        {formatTimestamp(seg.start)} - {formatTimestamp(seg.end)}
      </span>
      <span className={`min-w-0 flex-1 whitespace-pre-wrap break-words ${mutedClass(seg, matchSet, neighbours) || (spkStyle ? spkStyle.text : '')}`}>
        <Highlight text={seg.text} re={re} />
      </span>
      {onJump && matchSet.has(seg) && <JumpButton seg={seg} onJump={onJump} className="max-sm:basis-full" />}
    </li>
  );
});

function TranscriptViewer({ slug, episodeId, episode, focusTime }: Props) {
  const [source, setSource] = useState<Source>(
    episode.originalTranscriptAvailable ? 'original' : 'processed',
  );
  const [search, setSearch] = useState('');
  const [startText, setStartText] = useState('');
  const [endText, setEndText] = useState('');
  const [highlight, setHighlight] = useState(true);
  const [showSpeakers, setShowSpeakers] = useState(true);
  const [selectedSpeakers, setSelectedSpeakers] = useState<ReadonlySet<string>>(() => new Set());
  const [view, setView] = useUiPref('transcriptView');
  const [context, setContext] = useUiPref('transcriptContext');
  const [showAll, setShowAll] = useState(false);
  const [cursorSeg, setCursorSeg] = useState<OriginalSegment | null>(null);
  const [flash, setFlash] = useTransientState<Flash | null>(null, FLASH_MS);
  const listRef = useRef<HTMLDivElement>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  const backRef = useRef<HTMLButtonElement>(null);
  const scrolledFor = useRef<Flash | null>(null);
  const focusApplied = useRef(false);

  const query = useQuery({
    queryKey: [source === 'original' ? 'originalSegments' : 'finalSegments', slug, episodeId],
    queryFn: () => (source === 'original' ? getOriginalSegments : getFinalSegments)(slug, episodeId),
  });
  const segments = useMemo(() => query.data?.segments ?? [], [query.data]);
  const speakers: TranscriptSpeaker[] = useMemo(
    () => (source === 'original' ? query.data?.speakers ?? [] : []),
    [source, query.data],
  );
  const speakersActive = showSpeakers && source === 'original' && speakers.length > 0;
  const speakerStyleMap = useMemo(() => {
    const map = new Map<string, SpeakerStyle>();
    speakers.forEach((spk, i) => map.set(spk.speakerId, styleForSpeakerIndex(i)));
    return map;
  }, [speakers]);
  const markers = useMemo(() => episode.adMarkers ?? [], [episode.adMarkers]);
  const activeMarkers = highlight && source === 'original' && markers.length > 0 ? markers : null;

  const start = parseTimeInput(startText);
  const end = parseTimeInput(endText);
  const startBad = startText.trim() !== '' && start === null;
  const endBad = endText.trim() !== '' && end === null;
  // An empty End means the whole episode, so its placeholder is the latest segment end.
  const lastEnd = useMemo(
    () => (segments.length > 0 ? formatTimestamp(segments.reduce((m, s) => Math.max(m, s.end), 0)) : 'end'),
    [segments],
  );
  const needle = search.trim().toLowerCase();
  const re = useMemo(() => (needle ? new RegExp(escapeRegExp(needle), 'gi') : null), [needle]);
  // The full window is shown: no search term, or after jumping to a match.
  const browsing = !needle || showAll;

  const windowed = useMemo(() => segments.filter((seg) => {
    if (start !== null && seg.end <= start) return false;
    if (end !== null && seg.start >= end) return false;
    if (speakersActive && selectedSpeakers.size > 0) {
      return typeof seg.speaker === 'string' && selectedSpeakers.has(seg.speaker);
    }
    return true;
  }), [segments, start, end, speakersActive, selectedSpeakers]);
  const matchSet = useMemo(
    () => new Set(needle ? windowed.filter((seg) => seg.text.toLowerCase().includes(needle)) : []),
    [windowed, needle],
  );
  const neighbours = browsing ? 0 : context;
  // Matches plus `neighbours` segments each side, in one pass with a watermark.
  const filtered = useMemo(() => {
    if (browsing) return windowed;
    const out: OriginalSegment[] = [];
    let next = 0;
    windowed.forEach((seg, i) => {
      if (!matchSet.has(seg)) return;
      const hi = Math.min(windowed.length - 1, i + neighbours);
      for (let k = Math.max(next, i - neighbours); k <= hi; k++) out.push(windowed[k]);
      next = Math.max(next, hi + 1);
    });
    return out;
  }, [windowed, matchSet, browsing, neighbours]);
  // Paragraphs come from every segment so a filter never moves a boundary.
  const grouped = useMemo(
    () => groupParagraphs(
      segments,
      undefined,
      speakersActive,
      activeMarkers ? (prev, seg) => adFor(prev, activeMarkers) !== adFor(seg, activeMarkers) : undefined,
    ),
    [segments, speakersActive, activeMarkers],
  );
  const asParagraphs = view === 'paragraphs';
  const filteredParagraphs = useMemo(() => {
    if (!asParagraphs) return [];
    const keep = new Set(filtered);
    return grouped
      .map((p) => ({ start: p.start, members: p.segments.filter((s) => keep.has(s)) }))
      .filter((p) => p.members.length > 0);
  }, [asParagraphs, grouped, filtered]);
  // One entry per rendered row, so Next always moves the view.
  const matchList = useMemo(() => {
    if (!asParagraphs) return filtered.filter((seg) => matchSet.has(seg));
    return filteredParagraphs.flatMap((p) => p.members.find((seg) => matchSet.has(seg)) ?? []);
  }, [asParagraphs, filtered, filteredParagraphs, matchSet]);
  const matchIndex = useMemo(() => {
    const map = new Map<OriginalSegment, number>();
    if (!asParagraphs) {
      matchList.forEach((seg, i) => map.set(seg, i));
    } else {
      let i = 0;
      filteredParagraphs.forEach((p) => {
        const hits = p.members.filter((seg) => matchSet.has(seg));
        if (hits.length === 0) return;
        hits.forEach((seg) => map.set(seg, i));
        i++;
      });
    }
    return map;
  }, [asParagraphs, matchList, filteredParagraphs, matchSet]);
  const cursor = cursorSeg ? matchIndex.get(cursorSeg) : undefined;
  const { shown, reset, reveal, onScroll } = usePagedList(asParagraphs ? filteredParagraphs.length : filtered.length);
  const visibleParagraphs = useMemo(
    () => (asParagraphs ? filteredParagraphs.slice(0, shown) : []),
    [asParagraphs, filteredParagraphs, shown],
  );
  const visible = useMemo(
    () => (asParagraphs ? [] : filtered.slice(0, shown)),
    [asParagraphs, filtered, shown],
  );
  const paragraphBlocks = useMemo(
    () => (asParagraphs
      ? groupByAd(visibleParagraphs, (p) => (activeMarkers ? adFor(p.members[0], activeMarkers) : undefined))
      : []),
    [asParagraphs, visibleParagraphs, activeMarkers],
  );
  const lineBlocks = useMemo(
    () => (!asParagraphs
      ? groupByAd(visible, (seg) => (activeMarkers ? adFor(seg, activeMarkers) : undefined))
      : []),
    [asParagraphs, visible, activeMarkers],
  );
  // Row position of each segment in the rendered list.
  const posBySeg = useMemo(() => {
    const map = new Map<OriginalSegment, number>();
    if (asParagraphs) filteredParagraphs.forEach((p, i) => p.members.forEach((seg) => map.set(seg, i)));
    else filtered.forEach((seg, i) => map.set(seg, i));
    return map;
  }, [asParagraphs, filteredParagraphs, filtered]);
  const flashedPos = flash ? posBySeg.get(flash.seg) : undefined;

  const showInTranscript = useCallback((seg: OriginalSegment) => {
    setShowAll(true);
    setCursorSeg(seg);
    setFlash({ seg, block: 'start' });
  }, [setFlash]);
  const step = (dir: 1 | -1) => {
    if (matchList.length === 0) return;
    const next = cursor === undefined
      ? (dir === 1 ? 0 : matchList.length - 1)
      : (cursor + dir + matchList.length) % matchList.length;
    setCursorSeg(matchList[next]);
    setFlash({ seg: matchList[next], block: 'center' });
  };

  // Grow the window to the target row, then scroll once it has rendered.
  useEffect(() => {
    if (!flash || scrolledFor.current === flash) return;
    const pos = posBySeg.get(flash.seg);
    if (pos === undefined) return;
    reveal(pos);
    const row = listRef.current?.querySelector(`[data-row="${pos}"]`);
    if (!row) return;
    scrolledFor.current = flash;
    row.scrollIntoView({ block: flash.block });
  }, [flash, shown, posBySeg, reveal]);
  // A deep link names a second: flash the line that covers it, or the last one before it.
  useEffect(() => {
    if (focusTime === undefined || focusApplied.current || segments.length === 0) return;
    focusApplied.current = true;
    const seg = segments.find((s) => focusTime >= s.start && focusTime < s.end)
      ?? [...segments].reverse().find((s) => s.start <= focusTime) ?? segments[0];
    setFlash({ seg, block: 'center' });
  }, [focusTime, segments, setFlash]);
  // The clicked "Show in transcript" button unmounts, so hand focus to the way back.
  useEffect(() => {
    if (showAll) backRef.current?.focus();
  }, [showAll]);

  const backToMatches = () => {
    setShowAll(false);
    setCursorSeg(null);
    reset();
    if (listRef.current) listRef.current.scrollTop = 0;
    searchRef.current?.focus();
  };
  const onJump = browsing ? null : showInTranscript;
  const rowProps = {
    matchSet,
    neighbours,
    re,
    onJump,
    speakerStyles: speakersActive ? speakerStyleMap : null,
  };

  const onFilter = (apply: () => void) => {
    apply();
    reset();
    setShowAll(false);
    setCursorSeg(null);
  };

  const toggleSpeaker = (speakerId: string) => {
    onFilter(() => {
      setSelectedSpeakers((prev) => {
        const next = new Set(prev);
        if (next.has(speakerId)) next.delete(speakerId);
        else next.add(speakerId);
        return next;
      });
    });
  };

  const status = query.error instanceof ApiError ? query.error.status : undefined;
  const original404 = source === 'original' && query.isError && status === 404;

  // Original segments 404 (never stored as JSON) falls back to the plain
  // retained transcript via the older endpoint. Only fetched once the
  // segments query actually 404s, not on every render of Original.
  const transcriptQuery = useQuery({
    queryKey: ['originalTranscript', slug, episodeId],
    queryFn: () => getOriginalTranscript(slug, episodeId),
    enabled: original404,
  });

  // Pre-segment-storage episodes only have plain processed text, so Processed
  // falls back to it on an empty result or 404 only; any other error (e.g. 500) must still show as an error.
  const processedFallbackReady = source === 'processed'
    && ((query.isSuccess && segments.length === 0) || status === 404);
  const fallback = processedFallbackReady
    ? episode.transcript
    : original404 && transcriptQuery.isSuccess ? transcriptQuery.data : undefined;
  const fallbackPending = original404 && transcriptQuery.isLoading;
  const fallbackError = original404 && transcriptQuery.isError ? transcriptQuery.error : undefined;

  return (
    <div className="bg-card text-foreground rounded-lg border border-border flex flex-col overflow-hidden">
      <h2 className="sr-only">Transcript</h2>
      <div className="grid gap-4 p-4 border-b border-border">
        <div className="min-w-0">
          <label htmlFor="transcript-search" className={filterLabel}>Search</label>
          <div className="relative">
            <Search aria-hidden="true" className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground pointer-events-none" />
            <input
              id="transcript-search"
              ref={searchRef}
              type="search"
              placeholder="Word or phrase"
              value={search}
              onChange={(e) => onFilter(() => setSearch(e.target.value))}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && needle) {
                  e.preventDefault();
                  step(1);
                }
              }}
              className={`${filterControl} ${inputBase} pl-9 ${search ? 'pr-28' : ''}`}
            />
            {search && (
              <div className="absolute right-1.5 top-1/2 -translate-y-1/2 flex items-center gap-1">
                {needle && segments.length > 0 && (
                  <span
                    data-testid="transcript-search-match-pill"
                    className={`${badgeBase} ${tint.primary} pointer-events-none tabular-nums`}
                  >
                    {matchSet.size} {matchSet.size === 1 ? 'match' : 'matches'}
                  </span>
                )}
                <button
                  type="button"
                  onClick={() => onFilter(() => setSearch(''))}
                  aria-label="Clear transcript search"
                  className={`inline-flex items-center justify-center p-1.5 rounded text-muted-foreground hover:text-foreground touch-manipulation ${focusRing}`}
                >
                  <X aria-hidden="true" className="w-4 h-4" />
                </button>
              </div>
            )}
          </div>
        </div>
        <div className="grid grid-cols-2 min-[375px]:grid-cols-[auto_1fr_1fr] sm:grid-cols-3 gap-4">
          <div className="min-w-0 col-span-2 min-[375px]:col-span-1">
            <label htmlFor="transcript-source" className={filterLabel}>Source</label>
            <select
              id="transcript-source"
              value={source}
              onChange={(e) => onFilter(() => setSource(e.target.value as Source))}
              className={`${filterControl} ${selectBase}`}
            >
              <option value="original">Original</option>
              <option value="processed">Processed</option>
            </select>
          </div>
          <div className="min-w-0">
            <label htmlFor="transcript-start" className={filterLabel}>Start</label>
            <input
              id="transcript-start"
              aria-invalid={startBad}
              value={startText}
              placeholder="0:00"
              inputMode="numeric"
              onChange={(e) => onFilter(() => setStartText(e.target.value))}
              className={`${filterControl} ${inputBase} ${invalidField} tabular-nums`}
            />
          </div>
          <div className="min-w-0">
            <label htmlFor="transcript-end" className={filterLabel}>End</label>
            <input
              id="transcript-end"
              aria-invalid={endBad}
              value={endText}
              placeholder={lastEnd}
              inputMode="numeric"
              onChange={(e) => onFilter(() => setEndText(e.target.value))}
              className={`${filterControl} ${inputBase} ${invalidField} tabular-nums`}
            />
          </div>
        </div>
        <div className="flex flex-wrap items-end gap-x-4 gap-y-2">
          <div>
            <span className={filterLabel}>View</span>
            <SegmentedToggle
              variant="toolbar"
              tall
              options={VIEW_OPTIONS}
              value={view}
              onChange={(v) => { setView(v); reset(); }}
              ariaLabel="Transcript view"
            />
          </div>
          <div>
            <span className={filterLabel}>Context</span>
            <SegmentedToggle
              variant="toolbar"
              tall
              options={CONTEXT_OPTIONS}
              value={context}
              onChange={(c) => { setContext(c); if (!showAll) reset(); }}
              ariaLabel="Context segments"
              describedBy={needle ? undefined : 'transcript-context-hint'}
              disabled={!needle}
            />
          </div>
          {/* Own row on phones so View and Context fit side by side. */}
          {!needle && (
            <span id="transcript-context-hint" className="max-sm:basis-full sm:leading-11 text-xs text-muted-foreground">
              Needs a search term
            </span>
          )}
          {source === 'original' && markers.length > 0 && (
            <Checkbox
              checked={highlight}
              onChange={setHighlight}
              label="Highlight ads"
              className="min-h-11"
              labelClassName="text-sm text-muted-foreground"
            />
          )}
          {source === 'original' && speakers.length > 0 && (
            <Checkbox
              checked={showSpeakers}
              onChange={(checked) => {
                onFilter(() => {
                  setShowSpeakers(checked);
                  if (!checked) setSelectedSpeakers(new Set());
                });
              }}
              label="Show speakers"
              className="min-h-11"
              labelClassName="text-sm text-muted-foreground"
            />
          )}
        </div>
        {speakersActive && (
          <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Filter by speaker">
            <span className={`${filterLabel} mb-0`}>Speakers</span>
            {speakers.map((spk) => {
              const style = speakerStyleMap.get(spk.speakerId) ?? FALLBACK_SPEAKER_STYLE;
              const selected = selectedSpeakers.has(spk.speakerId);
              const dimmed = selectedSpeakers.size > 0 && !selected;
              return (
                <button
                  key={spk.speakerId}
                  type="button"
                  aria-pressed={selected}
                  title={`${spk.speakerId} — ${formatTimestamp(spk.totalSeconds)} (${(spk.share * 100).toFixed(1)}%, ${spk.turnCount} ${spk.turnCount === 1 ? 'turn' : 'turns'})`}
                  onClick={() => toggleSpeaker(spk.speakerId)}
                  className={`${badgeBase} ${style.chip} ${focusRing} cursor-pointer transition-opacity ${
                    selected ? `ring-1 ${style.ring}` : ''
                  } ${dimmed ? 'opacity-55 hover:opacity-90' : ''}`}
                >
                  <span className="font-mono font-semibold">{spk.speakerId}</span>
                  <span className="ml-1.5 tabular-nums opacity-85">
                    {Math.round(spk.share * 100)}% · {formatTimestamp(spk.totalSeconds)}
                  </span>
                </button>
              );
            })}
            {selectedSpeakers.size > 0 && (
              <button
                type="button"
                onClick={() => onFilter(() => setSelectedSpeakers(new Set()))}
                className={`${btnBase} ${btnGhost} text-xs px-2 py-0.5`}
              >
                All speakers
              </button>
            )}
          </div>
        )}
      </div>

      <div ref={listRef} className="h-[60dvh] min-h-80 sm:h-[70dvh] overflow-y-auto p-4" onScroll={onScroll}>
        {(query.isLoading || fallbackPending) && <SkeletonRows count={6} />}
        {fallbackError && (
          <p className="text-sm text-destructive">{getErrorMessage(fallbackError)}</p>
        )}
        {query.isError && !original404 && !fallback && (
          <p className="text-sm text-destructive">{getErrorMessage(query.error)}</p>
        )}
        {query.isSuccess && segments.length === 0 && !fallback && (
          <p className="text-sm text-muted-foreground">No transcript segments for this episode.</p>
        )}
        {fallback && (
          <pre className="whitespace-pre-wrap text-sm font-sans">
            <Highlight text={fallback} re={re} />
          </pre>
        )}
        {segments.length > 0 && filtered.length === 0 && (
          <p className="text-sm text-muted-foreground">No segments match the current filters.</p>
        )}
        {asParagraphs && paragraphBlocks.length > 0 && (
          <ol className="text-sm space-y-1">
            {paragraphBlocks.map((block) => (
              block.kind === 'item'
                ? <ParagraphRow key={`${block.item.start}-${block.row}`} para={block.item} row={block.row} flashed={block.row === flashedPos} inAd={false} {...rowProps} />
                : (
                  <AdGroupBlock key={`ad-${block.ad.start}-${block.items[0].row}`} ad={block.ad} listSpacing="space-y-1">
                    {block.items.map(({ row, item }) => (
                      <ParagraphRow key={`${item.start}-${row}`} para={item} row={row} flashed={row === flashedPos} inAd {...rowProps} />
                    ))}
                  </AdGroupBlock>
                )
            ))}
          </ol>
        )}
        {!asParagraphs && lineBlocks.length > 0 && (
          <ol className="text-sm space-y-px">
            {lineBlocks.map((block) => (
              block.kind === 'item'
                ? <LineRow key={`${block.item.start}-${block.row}`} seg={block.item} row={block.row} flashed={block.row === flashedPos} inAd={false} {...rowProps} />
                : (
                  <AdGroupBlock key={`ad-${block.ad.start}-${block.items[0].row}`} ad={block.ad} listSpacing="space-y-px">
                    {block.items.map(({ row, item }) => (
                      <LineRow key={`${item.start}-${row}`} seg={item} row={row} flashed={row === flashedPos} inAd {...rowProps} />
                    ))}
                  </AdGroupBlock>
                )
            ))}
          </ol>
        )}
      </div>

      <div className="px-4 py-2 sm:py-4 border-t border-border text-sm text-muted-foreground flex flex-wrap items-center gap-x-4 gap-y-1">
        {segments.length > 0 && (
          <span>
            {needle
              ? `${matchSet.size} ${matchSet.size === 1 ? 'match' : 'matches'} in ${windowed.length} segments`
              : `${filtered.length} of ${segments.length} segments`}
          </span>
        )}
        {fallback && 'Plain text, no timestamps'}
        {needle && showAll && (
          <button
            ref={backRef}
            type="button"
            onClick={backToMatches}
            className={`${touchTarget} px-1 rounded underline text-primary ${focusRing}`}
          >
            Back to matches
          </button>
        )}
        {needle && matchList.length > 0 && (
          <span className="flex items-center gap-2 sm:ml-auto">
            <span role="status" className="tabular-nums">
              {cursor !== undefined && `Match ${cursor + 1} of ${matchList.length}`}
            </span>
            <button type="button" onClick={() => step(-1)} className={`${btnBase} ${btnGhost} ${touchTarget}`}>
              Previous
            </button>
            <button type="button" onClick={() => step(1)} className={`${btnBase} ${btnGhost} ${touchTarget}`}>
              Next
            </button>
          </span>
        )}
      </div>
    </div>
  );
}

export default TranscriptViewer;
