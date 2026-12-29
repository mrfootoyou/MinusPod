import { describe, it, expect, vi, beforeEach } from 'vitest';
import { getUiPrefs, reloadUiPrefsFromStorage, setUiPref } from '../utils/uiPrefs';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import TranscriptViewer from './TranscriptViewer';
import type { EpisodeDetail } from '../api/types';
import { ApiError } from '../api/client';

const mockOriginal = vi.fn();
const mockFinal = vi.fn();
const mockOriginalTranscript = vi.fn();
vi.mock('../api/preferences', () => ({ putUiPreferences: () => Promise.resolve({ preferences: {} }) }));
vi.mock('../api/feeds', () => ({
  getOriginalSegments: (...a: unknown[]) => mockOriginal(...a),
  getFinalSegments: (...a: unknown[]) => mockFinal(...a),
  getOriginalTranscript: (...a: unknown[]) => mockOriginalTranscript(...a),
}));

const SEGS = [
  { start: 0, end: 10, text: 'Welcome to the show.' },
  { start: 10, end: 40, text: 'This episode is brought to you by Acme.' },
  { start: 40, end: 60, text: 'Back to batteries.' },
];
const episode = {
  id: 'a1b2c3d4e5f6', title: 'Batteries again', transcript: 'plain text only',
  originalTranscriptAvailable: true,
  adMarkers: [{ start: 10, end: 40, confidence: 0.9, sponsor: 'Acme' }],
} as unknown as EpisodeDetail;

function renderViewer(ep: EpisodeDetail = episode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <TranscriptViewer slug="example-podcast" episodeId="a1b2c3d4e5f6" episode={ep} />
    </QueryClientProvider>,
  );
}

describe('TranscriptViewer', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    localStorage.clear();
    reloadUiPrefsFromStorage();
    setUiPref('transcriptView', 'lines');
    mockOriginal.mockResolvedValue({ episodeId: 'a1b2c3d4e5f6', segments: SEGS });
    mockFinal.mockResolvedValue({ episodeId: 'a1b2c3d4e5f6', segments: [SEGS[0], SEGS[2]] });
  });

  it('shows original segments with timestamps and filters by search', async () => {
    renderViewer();
    await waitFor(() => screen.getByText('Welcome to the show.'));
    expect(mockOriginal).toHaveBeenCalledWith('example-podcast', 'a1b2c3d4e5f6');
    expect(screen.getByText('0:10 - 0:40')).toBeTruthy();
    await userEvent.type(screen.getByLabelText('Search'), 'acme');
    expect(screen.queryByText('Welcome to the show.')).toBeNull();
    expect(screen.getByText(/brought to you by/)).toBeTruthy();
    expect(screen.getByText('Acme', { selector: 'mark' })).toBeTruthy();
    expect(screen.getByTestId('transcript-search-match-pill').textContent).toBe('1 match');
    expect(screen.getByText('1 match in 3 segments')).toBeTruthy();
    await userEvent.click(screen.getByRole('button', { name: 'Clear transcript search' }));
    expect(screen.getByText('Welcome to the show.')).toBeTruthy();
    expect(screen.queryByTestId('transcript-search-match-pill')).toBeNull();
  });

  it('filters by time window and flags an unparsable time', async () => {
    renderViewer();
    await waitFor(() => screen.getByText('Welcome to the show.'));
    const start = screen.getByLabelText('Start');
    expect(start.getAttribute('aria-invalid')).toBe('false');
    await userEvent.type(start, '0:41');
    expect(screen.queryByText('Welcome to the show.')).toBeNull();
    expect(screen.getByText('Back to batteries.')).toBeTruthy();
    await userEvent.clear(start);
    await userEvent.type(start, 'x');
    expect(start.getAttribute('aria-invalid')).toBe('true');
    expect(screen.getByText('Welcome to the show.')).toBeTruthy();
  });

  it('highlights ad rows only in original mode', async () => {
    renderViewer();
    await waitFor(() => screen.getByText('Welcome to the show.'));
    const checkbox = screen.getByLabelText('Highlight ads') as HTMLInputElement;
    expect(checkbox.checked).toBe(true);
    expect(screen.getByText('Acme')).toBeTruthy();
    const row = screen.getByText(/brought to you by/).closest('li');
    expect(row?.className).toContain('bg-destructive/10');
    expect(row?.className).toContain('border-l-transparent');
    expect(row?.className).not.toContain('border-l-destructive');
    await userEvent.click(checkbox);
    expect(checkbox.checked).toBe(false);
    expect(screen.queryByText('Acme')).toBeNull();
    expect(screen.getByText(/brought to you by/).closest('li')?.className).toContain('bg-transparent');
    await userEvent.click(checkbox);
    expect(screen.getByText('Acme')).toBeTruthy();
    await userEvent.selectOptions(screen.getByLabelText('Source'), 'processed');
    await waitFor(() => expect(screen.queryByText(/brought to you by/)).toBeNull());
    expect(mockFinal).toHaveBeenCalledWith('example-podcast', 'a1b2c3d4e5f6');
    expect(screen.queryByLabelText('Highlight ads')).toBeNull();
  });

  it('falls back to plain text when processed segments 404', async () => {
    mockFinal.mockRejectedValue(new ApiError('Final segments not found', 404));
    renderViewer({ ...episode, originalTranscriptAvailable: false } as EpisodeDetail);
    await waitFor(() => screen.getByText('plain text only'));
    expect(mockOriginal).not.toHaveBeenCalled();
    expect((screen.getByLabelText('Source') as HTMLSelectElement).value).toBe('processed');
  });

  it('shows the error message instead of plain text on a non-404 processed error', async () => {
    mockFinal.mockRejectedValue(new ApiError('Something broke', 500));
    renderViewer({ ...episode, originalTranscriptAvailable: false } as EpisodeDetail);
    await waitFor(() => screen.getByText('Something broke'));
    expect(screen.queryByText('plain text only')).toBeNull();
  });

  it('falls back to the original transcript text on a 404 for original segments', async () => {
    mockOriginal.mockRejectedValue(new ApiError('Original segments not found', 404));
    mockOriginalTranscript.mockResolvedValue('the retained pre-cut transcript');
    renderViewer();
    await waitFor(() => screen.getByText('the retained pre-cut transcript'));
    expect(mockOriginalTranscript).toHaveBeenCalledWith('example-podcast', 'a1b2c3d4e5f6');
    expect(screen.getByText('Plain text, no timestamps')).toBeTruthy();
  });
});

describe('TranscriptViewer loading placeholder', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockOriginal.mockResolvedValue({ episodeId: 'a1b2c3d4e5f6', segments: SEGS });
    mockFinal.mockResolvedValue({ episodeId: 'a1b2c3d4e5f6', segments: [SEGS[0], SEGS[2]] });
  });

  it('shows segment skeletons while the transcript query is pending', async () => {
    mockOriginal.mockReturnValueOnce(new Promise(() => {}));
    renderViewer();
    expect(await screen.findByTestId('skeleton-rows')).toBeTruthy();
  });

  it('drops the skeletons once the segments land', async () => {
    renderViewer();
    await waitFor(() => screen.getByText('Welcome to the show.'));
    expect(screen.queryByTestId('skeleton-rows')).toBeNull();
  });
});

describe('TranscriptViewer paragraphs', () => {
  // Pauses of 2 s after segments 2 and 5 split the 7 segments into 3 paragraphs.
  const PSEGS = [
    { start: 0, end: 2, text: 'Welcome to the show.' },
    { start: 2, end: 4, text: 'Today we talk batteries.' },
    { start: 6, end: 8, text: 'This episode is brought to you by Acme.' },
    { start: 8, end: 10, text: 'Use code SAVE at checkout.' },
    { start: 12, end: 14, text: 'Back to batteries.' },
    { start: 14, end: 16, text: 'Lithium is everywhere.' },
  ];
  const adEpisode = {
    ...episode,
    adMarkers: [{ start: 8, end: 10, confidence: 0.9, sponsor: 'Acme' }],
  } as unknown as EpisodeDetail;

  beforeEach(() => {
    vi.clearAllMocks();
    localStorage.clear();
    reloadUiPrefsFromStorage();
    mockOriginal.mockResolvedValue({ episodeId: 'a1b2c3d4e5f6', segments: PSEGS });
  });

  it('renders paragraphs by default with one start label each', async () => {
    renderViewer(adEpisode);
    await waitFor(() => screen.getByText(/Welcome to the show\./));
    // Highlight ads defaults on, so segment 6-8 (non-ad) and 8-10 (ad) split into 4 paragraphs.
    expect(screen.getAllByRole('listitem')).toHaveLength(4);
    expect(screen.getByText('0:00')).toBeTruthy();
    expect(screen.getByText('0:06')).toBeTruthy();
    expect(screen.getByText('0:08')).toBeTruthy();
    expect(screen.getByText('0:12')).toBeTruthy();
    expect(screen.queryByText('0:00 - 0:02')).toBeNull();
    expect(screen.getAllByRole('listitem')[0].textContent).toContain('Welcome to the show. Today we talk batteries.');
  });

  it('switches to Lines for one row per segment and stores the choice', async () => {
    renderViewer(adEpisode);
    await waitFor(() => screen.getByText(/Welcome to the show\./));
    await userEvent.click(screen.getByRole('button', { name: 'Lines' }));
    expect(screen.getAllByRole('listitem')).toHaveLength(PSEGS.length);
    expect(screen.getByText('0:00 - 0:02')).toBeTruthy();
    expect(getUiPrefs().transcriptView).toBe('lines');
    await userEvent.click(screen.getByRole('button', { name: 'Paragraphs' }));
    expect(screen.getAllByRole('listitem')).toHaveLength(4);
    expect(getUiPrefs().transcriptView).toBe('paragraphs');
  });

  it('restores a stored Lines choice', async () => {
    setUiPref('transcriptView', 'lines');
    renderViewer(adEpisode);
    await waitFor(() => screen.getByText('Welcome to the show.'));
    expect(screen.getAllByRole('listitem')).toHaveLength(PSEGS.length);
  });

  it('still filters by search per member and keeps the surviving paragraph', async () => {
    renderViewer(adEpisode);
    await waitFor(() => screen.getByText(/Welcome to the show\./));
    await userEvent.type(screen.getByLabelText('Search'), 'lithium');
    expect(screen.getAllByRole('listitem')).toHaveLength(1);
    expect(screen.getByText('Lithium', { selector: 'mark' })).toBeTruthy();
    expect(screen.queryByText(/Back to batteries/)).toBeNull();
    expect(screen.getByText('1 match in 6 segments')).toBeTruthy();
  });

  it('breaks paragraphs on ad boundaries and highlights the ad paragraph', async () => {
    renderViewer(adEpisode);
    await waitFor(() => screen.getByText(/Welcome to the show\./));
    // Highlight ads is on by default: segment 6-8 (non-ad) and segment 8-10 (ad) split into separate paragraphs.
    expect(screen.getAllByRole('listitem')).toHaveLength(4);
    const adRow = screen.getByText('Use code SAVE at checkout.').closest('li');
    const nonAdRow = screen.getByText('This episode is brought to you by Acme.').closest('li');
    expect(adRow?.className).toContain('bg-destructive/10');
    expect(adRow?.className).toContain('border-l-transparent');
    expect(nonAdRow?.className).toContain('bg-transparent');
    expect(nonAdRow?.className).not.toContain('bg-destructive');
    expect(adRow?.closest('[data-ad-group]')?.querySelector('[data-ad-label]')?.textContent).toBe('Acme');
    expect(nonAdRow?.closest('[data-ad-group]')).toBeNull();
    // Unchecking Highlight ads merges segments 6-8 and 8-10 back into one paragraph and removes the ad block.
    await userEvent.click(screen.getByLabelText('Highlight ads'));
    expect(screen.getAllByRole('listitem')).toHaveLength(3);
    expect(document.querySelectorAll('[data-ad-group]')).toHaveLength(0);
    expect(screen.getByText('Use code SAVE at checkout.').closest('li')?.className).toContain('bg-transparent');
  });

  it('falls back to paragraphs when storage throws', async () => {
    const get = vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => { throw new Error('blocked'); });
    const set = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => { throw new Error('blocked'); });
    try {
      renderViewer(adEpisode);
      await waitFor(() => screen.getByText(/Welcome to the show\./));
      expect(screen.getAllByRole('listitem')).toHaveLength(4);
      await userEvent.click(screen.getByRole('button', { name: 'Lines' }));
      expect(screen.getAllByRole('listitem')).toHaveLength(PSEGS.length);
    } finally {
      get.mockRestore();
      set.mockRestore();
    }
  });
});

describe('TranscriptViewer search context and navigation', () => {
  const CSEGS = [
    { start: 0, end: 10, text: 'Welcome to the show.' },
    { start: 10, end: 20, text: 'Our blog has notes.' },
    { start: 20, end: 30, text: 'Next topic is batteries.' },
    { start: 30, end: 40, text: 'Lithium is everywhere.' },
    { start: 40, end: 50, text: 'Read the blog today.' },
    { start: 50, end: 60, text: 'Thanks for listening.' },
  ];
  const scroll = vi.fn();

  beforeEach(() => {
    vi.clearAllMocks();
    localStorage.clear();
    reloadUiPrefsFromStorage();
    setUiPref('transcriptView', 'lines');
    mockOriginal.mockResolvedValue({ episodeId: 'a1b2c3d4e5f6', segments: CSEGS });
    Element.prototype.scrollIntoView = scroll;
  });

  it('disables Context without a search and shows muted neighbours with it', async () => {
    renderViewer();
    await waitFor(() => screen.getByText('Welcome to the show.'));
    expect(screen.getByRole('button', { name: '1' }).getAttribute('aria-disabled')).toBe('true');
    expect(screen.getByText('Needs a search term')).toBeTruthy();
    expect(document.querySelector('[aria-describedby="transcript-context-hint"]')).not.toBeNull();
    await userEvent.type(screen.getByLabelText('Search'), 'blog');
    await userEvent.click(screen.getByRole('button', { name: '1' }));
    expect(getUiPrefs().transcriptContext).toBe(1);
    expect(screen.getByText('Welcome to the show.').className).toContain('text-muted-foreground');
    expect(screen.getAllByText('blog', { selector: 'mark' })).toHaveLength(2);
    expect(screen.getByText(/Our/).className).not.toContain('text-muted-foreground');
    expect(screen.queryByText('Lithium is everywhere.')).not.toBeNull();
    expect(screen.getByText('2 matches in 6 segments')).toBeTruthy();
  });

  it('adds neighbours to paragraphs before grouping', async () => {
    setUiPref('transcriptView', 'paragraphs');
    setUiPref('transcriptContext', 1);
    renderViewer();
    await waitFor(() => screen.getByText(/Welcome to the show\./));
    await userEvent.type(screen.getByLabelText('Search'), 'blog');
    expect(screen.getByText('Welcome to the show.').className).toContain('text-muted-foreground');
  });

  it('jumps to the match in the full transcript and back', async () => {
    renderViewer();
    await waitFor(() => screen.getByText('Welcome to the show.'));
    await userEvent.type(screen.getByLabelText('Search'), 'blog');
    expect(screen.queryByText('Welcome to the show.')).toBeNull();
    await userEvent.click(screen.getAllByRole('button', { name: /^Show in transcript/ })[1]);
    expect(screen.getByText('Welcome to the show.')).toBeTruthy();
    expect(screen.getByText('2 matches in 6 segments')).toBeTruthy();
    expect(scroll).toHaveBeenLastCalledWith({ block: 'start' });
    const row = document.querySelector('[data-row="4"]');
    expect(row?.className).toContain('bg-primary/20');
    expect(screen.getAllByText('blog', { selector: 'mark' })).toHaveLength(2);
    await userEvent.click(screen.getByRole('button', { name: 'Back to matches' }));
    expect(screen.queryByText('Welcome to the show.')).toBeNull();
    expect(screen.getByText('2 matches in 6 segments')).toBeTruthy();
  });

  it('cycles matches with Next and Previous and advances on Enter', async () => {
    renderViewer();
    await waitFor(() => screen.getByText('Welcome to the show.'));
    const search = screen.getByLabelText('Search');
    await userEvent.type(search, 'blog');
    await userEvent.click(screen.getByRole('button', { name: 'Next' }));
    expect(screen.getByText('Match 1 of 2')).toBeTruthy();
    expect(scroll).toHaveBeenLastCalledWith({ block: 'center' });
    await userEvent.click(screen.getByRole('button', { name: 'Next' }));
    expect(screen.getByText('Match 2 of 2')).toBeTruthy();
    await userEvent.click(screen.getByRole('button', { name: 'Next' }));
    expect(screen.getByText('Match 1 of 2')).toBeTruthy();
    await userEvent.click(screen.getByRole('button', { name: 'Previous' }));
    expect(screen.getByText('Match 2 of 2')).toBeTruthy();
    await userEvent.type(search, '{Enter}');
    expect(screen.getByText('Match 1 of 2')).toBeTruthy();
  });

  it('counts one match per paragraph row in paragraphs view', async () => {
    setUiPref('transcriptView', 'paragraphs');
    mockOriginal.mockResolvedValue({ episodeId: 'a1b2c3d4e5f6', segments: [
      { start: 0, end: 2, text: 'Blog one.' },
      { start: 2, end: 4, text: 'Blog two.' },
      { start: 10, end: 12, text: 'Other blog.' },
    ] });
    renderViewer();
    await waitFor(() => screen.getByText(/Blog one\./));
    await userEvent.type(screen.getByLabelText('Search'), 'blog');
    await userEvent.click(screen.getByRole('button', { name: 'Next' }));
    expect(screen.getByText('Match 1 of 2')).toBeTruthy();
    expect(screen.getByText('3 matches in 3 segments')).toBeTruthy();
  });

  it('keeps the paged window when Context changes while browsing', async () => {
    renderViewer();
    await waitFor(() => screen.getByText('Welcome to the show.'));
    await userEvent.type(screen.getByLabelText('Search'), 'blog');
    await userEvent.click(screen.getAllByRole('button', { name: /^Show in transcript/ })[0]);
    scroll.mockClear();
    await userEvent.click(screen.getByRole('button', { name: '3' }));
    expect(screen.getByText('Welcome to the show.')).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Back to matches' })).toBeTruthy();
  });

  it('uses the Start/End window as the footer denominator', async () => {
    renderViewer();
    await waitFor(() => screen.getByText('Welcome to the show.'));
    await userEvent.type(screen.getByLabelText('Start'), '0:00');
    await userEvent.type(screen.getByLabelText('End'), '0:45');
    expect(screen.queryByText('Thanks for listening.')).toBeNull();
    await userEvent.type(screen.getByLabelText('Search'), 'blog');
    expect(screen.getByText('2 matches in 5 segments')).toBeTruthy();
  });

  it('flashes the line that covers a deep-linked second and scrolls to it', async () => {
    scroll.mockClear();
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={client}>
        <TranscriptViewer slug="example-podcast" episodeId="a1b2c3d4e5f6" episode={episode} focusTime={25} />
      </QueryClientProvider>,
    );
    const row = (await screen.findByText('Next topic is batteries.')).closest('li');
    await waitFor(() => expect(row?.className).toContain('bg-primary/20'));
    expect(scroll).toHaveBeenCalledWith({ block: 'center' });
  });
});

describe('TranscriptViewer ad badge labels', () => {
  const LABEL_SEGS = [
    { start: 0, end: 10, text: 'Named sponsor segment.' },
    { start: 12, end: 22, text: 'Unnamed sponsor segment.' },
    { start: 24, end: 34, text: 'Opening theme segment.' },
    { start: 36, end: 46, text: 'Closing credits segment.' },
    { start: 48, end: 58, text: 'Patreon mention segment.' },
    { start: 60, end: 70, text: 'Blank sponsor recap segment.' },
    { start: 72, end: 82, text: 'Uncategorized legacy segment.' },
  ];
  const labelEpisode = {
    ...episode,
    adMarkers: [
      { start: 0, end: 10, confidence: 0.9, sponsor: 'Acme', category: 'sponsor' },
      { start: 12, end: 22, confidence: 0.9, category: 'sponsor' },
      { start: 24, end: 34, confidence: 0.9, category: 'intro' },
      { start: 36, end: 46, confidence: 0.9, category: 'outro' },
      { start: 48, end: 58, confidence: 0.9, category: 'self_promo' },
      { start: 60, end: 70, confidence: 0.9, sponsor: '   ', category: 'recap' },
      { start: 72, end: 82, confidence: 0.9 },
    ],
  } as unknown as EpisodeDetail;

  beforeEach(() => {
    vi.clearAllMocks();
    localStorage.clear();
    reloadUiPrefsFromStorage();
    mockOriginal.mockResolvedValue({ episodeId: 'a1b2c3d4e5f6', segments: LABEL_SEGS });
  });

  it.each(['lines', 'paragraphs'] as const)(
    'shows sponsor, else non-ad category label, else Ad in %s view',
    async (view) => {
      setUiPref('transcriptView', view);
      renderViewer(labelEpisode);
      await waitFor(() => screen.getByText('Named sponsor segment.'));
      expect((screen.getByLabelText('Highlight ads') as HTMLInputElement).checked).toBe(true);

      const badgeFor = (text: string) =>
        screen.getByText(text).closest('[data-ad-group]')?.querySelector('[data-ad-label]')?.textContent;

      expect(badgeFor('Named sponsor segment.')).toBe('Acme');
      expect(badgeFor('Unnamed sponsor segment.')).toBe('Ad');
      expect(badgeFor('Opening theme segment.')).toBe('Intro');
      expect(badgeFor('Closing credits segment.')).toBe('Outro');
      expect(badgeFor('Patreon mention segment.')).toBe('Self-promo');
      expect(badgeFor('Blank sponsor recap segment.')).toBe('Recap');
      expect(badgeFor('Uncategorized legacy segment.')).toBe('Ad');
    },
  );
});

describe('TranscriptViewer speakers', () => {
  const SPK_SEGS = [
    { start: 0, end: 2, text: 'Host opening.', speaker: 'S0' },
    { start: 2, end: 4, text: 'Guest reply.', speaker: 'S1' },
    { start: 4, end: 6, text: 'Unassigned pause.', speaker: null },
  ];
  const SPK_LIST = [
    { speakerId: 'S0', totalSeconds: 2, share: 0.5, turnCount: 1 },
    { speakerId: 'S1', totalSeconds: 2, share: 0.5, turnCount: 1 },
  ];

  beforeEach(() => {
    vi.clearAllMocks();
    localStorage.clear();
    reloadUiPrefsFromStorage();
    mockOriginal.mockResolvedValue({
      episodeId: 'a1b2c3d4e5f6',
      segments: SPK_SEGS,
      speakers: SPK_LIST,
    });
  });

  it('mirrors rail colors on unselected chips and toggles outer selection ring and filtering', async () => {
    setUiPref('transcriptView', 'lines');
    renderViewer();
    await waitFor(() => screen.getByText('Host opening.'));
    expect((screen.getByLabelText('Show speakers') as HTMLInputElement).checked).toBe(true);

    const s0Chip = screen.getByRole('button', { name: /S0/ });
    const s1Chip = screen.getByRole('button', { name: /S1/ });

    expect(s0Chip.getAttribute('aria-pressed')).toBe('false');
    expect(s0Chip.className).toContain('border-l-4');
    expect(s0Chip.className).toContain('border-l-c-blue');
    expect(s0Chip.className).not.toContain('ring-c-blue');

    expect(s1Chip.getAttribute('aria-pressed')).toBe('false');
    expect(s1Chip.className).toContain('border-l-4');
    expect(s1Chip.className).toContain('border-l-warning');

    await userEvent.click(s1Chip);
    expect(s1Chip.getAttribute('aria-pressed')).toBe('true');
    expect(s1Chip.className).toContain('ring-1');
    expect(s1Chip.className).toContain('ring-warning');
    expect(s1Chip.className).not.toContain('ring-inset');
    expect(screen.queryByText('Host opening.')).toBeNull();
    expect(screen.getByText('Guest reply.')).toBeTruthy();
    expect(screen.queryByText('Unassigned pause.')).toBeNull();

    await userEvent.click(s0Chip);
    expect(s0Chip.getAttribute('aria-pressed')).toBe('true');
    expect(s0Chip.className).toContain('ring-1');
    expect(s0Chip.className).toContain('ring-c-blue');
    expect(s0Chip.className).not.toContain('ring-inset');
    expect(screen.getByText('Host opening.')).toBeTruthy();
    expect(screen.getByText('Guest reply.')).toBeTruthy();
  });

  it.each(['lines', 'paragraphs'] as const)(
    'tints timestamp pills for assigned rows in %s view and leaves unassigned rows neutral',
    async (view) => {
      setUiPref('transcriptView', view);
      renderViewer();
      await waitFor(() => screen.getByText('Host opening.'));
      expect((screen.getByLabelText('Show speakers') as HTMLInputElement).checked).toBe(true);

      const hostRow = screen.getByText('Host opening.').closest('li')!;
      const guestRow = screen.getByText('Guest reply.').closest('li')!;
      const unassignedRow = screen.getByText('Unassigned pause.').closest('li')!;

      const hostPill = hostRow.querySelector('span.font-mono')!;
      const guestPill = guestRow.querySelector('span.font-mono')!;
      const unassignedPill = unassignedRow.querySelector('span.font-mono')!;

      expect(hostPill.className).toContain('bg-c-blue/20');
      expect(hostPill.className).toContain('text-c-blue-on-tint');
      expect(hostPill.className).toContain('border-c-blue/40');

      expect(guestPill.className).toContain('bg-warning/20');
      expect(guestPill.className).toContain('text-warning-on-tint');
      expect(guestPill.className).toContain('border-warning/40');

      expect(unassignedRow.className).toContain('border-l-transparent');
      expect(unassignedPill.className).toContain('bg-secondary/40');
      expect(unassignedPill.className).toContain('border-border');

      await userEvent.click(screen.getByLabelText('Show speakers'));
      expect(screen.queryByRole('group', { name: 'Filter by speaker' })).toBeNull();
      const hostRowOff = screen.getByText('Host opening.').closest('li')!;
      expect(hostRowOff.className).toContain('border-l-transparent');
      expect(hostRowOff.querySelector('span.font-mono')!.className).toContain('bg-secondary/40');
    },
  );

  it('uses distinct lime, indigo, and success slots for S4-S6 without primary, destructive, pink, or neutral', async () => {
    const sevenSpeakers = Array.from({ length: 7 }, (_, i) => ({
      speakerId: `S${i}`,
      totalSeconds: 10,
      share: 1 / 7,
      turnCount: 1,
    }));
    const sevenSegs = sevenSpeakers.map((s, i) => ({
      start: i * 2,
      end: i * 2 + 2,
      text: `Line by ${s.speakerId}.`,
      speaker: s.speakerId,
    }));
    mockOriginal.mockResolvedValue({
      episodeId: 'a1b2c3d4e5f6',
      segments: sevenSegs,
      speakers: sevenSpeakers,
    });
    setUiPref('transcriptView', 'lines');
    renderViewer();
    await waitFor(() => screen.getByText('Line by S6.'));
    expect((screen.getByLabelText('Show speakers') as HTMLInputElement).checked).toBe(true);

    const s4Chip = screen.getByRole('button', { name: /S4/ });
    const s5Chip = screen.getByRole('button', { name: /S5/ });
    const s6Chip = screen.getByRole('button', { name: /S6/ });

    expect(s4Chip.className).toContain('border-l-lime-600');
    expect(s5Chip.className).toContain('border-l-indigo-600');
    expect(s6Chip.className).toContain('border-l-success');

    for (const s of sevenSpeakers) {
      const chip = screen.getByRole('button', { name: new RegExp(s.speakerId) });
      expect(chip.className).not.toContain('primary');
      expect(chip.className).not.toContain('destructive');
      expect(chip.className).not.toContain('c-pink');
      expect(chip.className).not.toContain('bg-muted');
    }
  });

  it.each(['lines', 'paragraphs'] as const)(
    'merges consecutive rows from the same ad into one block and splits adjacent ads in %s view',
    async (view) => {
      const adSegs = [
        { start: 0, end: 2, text: 'Show intro.', speaker: 'S0' },
        { start: 4, end: 6, text: 'ADT line one.', speaker: 'S1' },
        { start: 8, end: 10, text: 'ADT line two.', speaker: 'S1' },
        { start: 12, end: 14, text: 'Mazda line one.', speaker: 'S6' },
        { start: 16, end: 18, text: 'Mazda line two.', speaker: null },
        { start: 20, end: 22, text: 'Back to show.', speaker: 'S0' },
      ];
      const adEp = {
        ...episode,
        adMarkers: [
          { start: 4, end: 10, confidence: 0.9, sponsor: 'ADT' },
          { start: 12, end: 18, confidence: 0.9, sponsor: 'Mazda' },
        ],
      } as unknown as EpisodeDetail;
      mockOriginal.mockResolvedValue({
        episodeId: 'a1b2c3d4e5f6',
        segments: adSegs,
      });
      setUiPref('transcriptView', view);
      renderViewer(adEp);
      await waitFor(() => screen.getByText('ADT line one.'));
      expect((screen.getByLabelText('Highlight ads') as HTMLInputElement).checked).toBe(true);

      const groups = document.querySelectorAll('[data-ad-group]');
      expect(groups).toHaveLength(2);
      expect(groups[0].className).toContain('border-r-4');
      expect(groups[0].className).toContain('border-r-destructive');
      expect(groups[1].className).toContain('border-r-4');
      expect(groups[1].className).toContain('border-r-destructive');
      expect(groups[0].querySelectorAll('[data-ad-label]')).toHaveLength(1);
      expect(groups[0].querySelector('[data-ad-label]')?.textContent).toBe('ADT');
      expect(groups[0].textContent).toContain('0:04 – 0:10');
      expect(groups[1].querySelectorAll('[data-ad-label]')).toHaveLength(1);
      expect(groups[1].querySelector('[data-ad-label]')?.textContent).toBe('Mazda');
      expect(groups[1].textContent).toContain('0:12 – 0:18');
      expect(screen.getAllByText('ADT')).toHaveLength(1);
      expect(screen.getAllByText('Mazda')).toHaveLength(1);
      expect(screen.getByText('ADT line one.').closest('[data-ad-group]')).toBe(groups[0]);
      expect(screen.getByText('ADT line two.').closest('[data-ad-group]')).toBe(groups[0]);
      expect(screen.getByText('Mazda line one.').closest('[data-ad-group]')).toBe(groups[1]);
      expect(screen.getByText('Mazda line two.').closest('[data-ad-group]')).toBe(groups[1]);
      expect(screen.getByText('Show intro.').closest('[data-ad-group]')).toBeNull();
      expect(screen.getByText('Back to show.').closest('[data-ad-group]')).toBeNull();
    },
  );

  it('keeps speaker colors on the rail and timestamp pill only without filling the text area', async () => {
    const sevenSpeakers = Array.from({ length: 7 }, (_, i) => ({
      speakerId: `S${i}`,
      totalSeconds: 10,
      share: 1 / 7,
      turnCount: 1,
    }));
    const mixedSegs = [
      { start: 0, end: 2, text: 'Host row.', speaker: 'S0' },
      { start: 4, end: 6, text: 'Guest ad row.', speaker: 'S1' },
      { start: 8, end: 10, text: 'Success ad row.', speaker: 'S6' },
      { start: 12, end: 14, text: 'Unassigned ad row.', speaker: null },
    ];
    const adEp = {
      ...episode,
      adMarkers: [{ start: 4, end: 14, confidence: 0.9, sponsor: 'Acme' }],
    } as unknown as EpisodeDetail;
    mockOriginal.mockResolvedValue({
      episodeId: 'a1b2c3d4e5f6',
      segments: mixedSegs,
      speakers: sevenSpeakers,
    });
    setUiPref('transcriptView', 'lines');
    renderViewer(adEp);
    await waitFor(() => screen.getByText('Host row.'));
    expect((screen.getByLabelText('Highlight ads') as HTMLInputElement).checked).toBe(true);
    expect((screen.getByLabelText('Show speakers') as HTMLInputElement).checked).toBe(true);

    const hostRow = screen.getByText('Host row.').closest('li')!;
    const guestAdRow = screen.getByText('Guest ad row.').closest('li')!;
    const successAdRow = screen.getByText('Success ad row.').closest('li')!;
    const unassignedAdRow = screen.getByText('Unassigned ad row.').closest('li')!;

    expect(hostRow.className).toContain('bg-transparent');
    expect(hostRow.className).not.toContain('bg-c-blue/10');
    expect(hostRow.className).toContain('border-l-c-blue');
    expect(hostRow.querySelector('span.font-mono')!.className).toContain('bg-c-blue/20');

    expect(guestAdRow.className).toContain('bg-destructive/10');
    expect(guestAdRow.className).not.toContain('bg-warning/10');
    expect(guestAdRow.className).toContain('border-l-warning');
    expect(guestAdRow.querySelector('span.font-mono')!.className).toContain('bg-warning/20');

    expect(successAdRow.className).toContain('bg-destructive/10');
    expect(successAdRow.className).not.toContain('bg-success/10');
    expect(successAdRow.className).toContain('border-l-success');
    expect(successAdRow.querySelector('span.font-mono')!.className).toContain('bg-success/20');

    expect(unassignedAdRow.className).toContain('bg-destructive/10');
    expect(unassignedAdRow.className).toContain('border-l-transparent');
    expect(unassignedAdRow.querySelector('span.font-mono')!.className).toContain('bg-secondary/40');
  });

  it('gives S0-S6 solid styles, S7-S13 hatched styles, and S14+ hollow ticked styles with constant 4px rails', async () => {
    const fifteenSpeakers = Array.from({ length: 15 }, (_, i) => ({
      speakerId: `S${i}`,
      totalSeconds: 10,
      share: 1 / 15,
      turnCount: 1,
    }));
    const fifteenSegs = fifteenSpeakers.map((s, i) => ({
      start: i * 2,
      end: i * 2 + 2,
      text: `Utterance ${s.speakerId}.`,
      speaker: s.speakerId,
    }));
    mockOriginal.mockResolvedValue({
      episodeId: 'a1b2c3d4e5f6',
      segments: fifteenSegs,
      speakers: fifteenSpeakers,
    });
    setUiPref('transcriptView', 'lines');
    renderViewer();
    await waitFor(() => screen.getByText('Utterance S14.'));

    const chipClasses = new Set<string>();
    for (let i = 0; i < 15; i++) {
      const id = `S${i}`;
      const chip = screen.getByRole('button', { name: new RegExp(`^${id}\\b`) });
      const row = screen.getByText(`Utterance ${id}.`).closest('li')!;
      const pill = row.querySelector('span.font-mono')!;
      chipClasses.add(chip.className);

      expect(row.className).toContain('border-l-4');
      expect(row.className).toContain('pl-3');
      expect(row.className).not.toContain('border-l-2');
      expect(row.className).not.toContain('border-dashed');

      if (i < 7) {
        expect(chip.className).not.toContain('repeating-linear-gradient');
        expect(chip.className).not.toContain('bg-transparent');
        expect(row.className).not.toContain('repeating-linear-gradient');
        expect(pill.className).not.toContain('repeating-linear-gradient');
        expect(pill.className).not.toContain('bg-transparent');
      } else if (i < 14) {
        expect(chip.className).toContain('repeating-linear-gradient(-45deg');
        expect(row.className).toContain('repeating-linear-gradient(-45deg');
        expect(pill.className).toContain('repeating-linear-gradient(-45deg');
      } else {
        expect(chip.className).toContain('bg-transparent');
        expect(chip.className).toContain('repeating-linear-gradient(0deg');
        expect(row.className).toContain('repeating-linear-gradient(0deg');
        expect(pill.className).toContain('bg-transparent');
      }
    }

    expect(chipClasses.size).toBe(15);
    expect(screen.getByRole('button', { name: /^S7\b/ }).className).toContain('--c-purple');
    expect(screen.getByRole('button', { name: /^S12\b/ }).className).toContain('--c-blue');
    expect(screen.getByRole('button', { name: /^S13\b/ }).className).toContain('--warning');
  });
});
