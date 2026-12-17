export interface SectionModeBadge {
  label: string;
  title: string;
}

/**
 * Quiet applicability badges for Settings CollapsibleSections, keyed by resolvedKey.
 * Sections that apply across all modes are omitted to keep the header clean.
 */
export const SECTION_MODE_BADGES: Record<string, SectionModeBadge> = {
  'settings-section-ad-reviewer': {
    label: 'Standard only',
    title: 'Skipped in Single-pass (Lite) and Cue-only modes.',
  },
  'settings-section-audio-fingerprinting': {
    label: 'Standard only',
    title: 'Skipped in Single-pass (Lite) and Cue-only modes.',
  },
  'settings-section-seed-sponsors': {
    label: 'Standard only',
    title: 'Not injected in Single-pass (Lite); uses feed patterns and transcript-matched sponsors instead.',
  },
  'settings-section-ad-addressing-mode': {
    label: 'Standard only',
    title: 'Single-pass (Lite) always uses integer cue IDs with strict JSON schema.',
  },
  'settings-section-audio-cue-detection': {
    label: 'Standard / Cue-only',
    title: 'Skipped in Single-pass (Lite) mode.',
  },
  'settings-section-learned-ad-positions': {
    label: 'Standard only',
    title: 'Skipped in Single-pass (Lite) mode.',
  },
  'settings-section-ad-detection': {
    label: 'Partial in Lite',
    title: 'In Single-pass (Lite), only Minimum cut confidence and Hold for review apply; window, verification, learning, splice, and differential controls are skipped.',
  },
  'settings-section-prompts': {
    label: 'Partial in Lite',
    title: 'Single-pass (Lite) uses its built-in detection prompt; Chapter and Pattern cleanup prompts still apply, while Detection and Verification prompts are skipped.',
  },
  'settings-section-llm-tunables': {
    label: 'Partial in Lite',
    title: 'In Single-pass (Lite), Detection temperature, max tokens, and reasoning apply; window geometry, parallelism, and verification/review tunables are skipped.',
  },
};
