import { describe, it, expect } from 'vitest';
import { PROCESSING_MODE_HINTS, PROCESSING_MODE_LABELS, processingModeHint, processingModeOptionLabel } from './processingMode';

describe('processingModeHint', () => {
  it('leaves every hint alone when a provider is set', () => {
    expect(processingModeHint('standard', true)).toBe(PROCESSING_MODE_HINTS.standard);
    expect(processingModeHint('keep_content', true)).toBe(PROCESSING_MODE_HINTS.keep_content);
  });

  it('describes model-free detection for Standard under None without repeating the reason', () => {
    const hint = processingModeHint('standard', false);
    expect(hint.text).toBe(
      'Cuts ads found by text patterns, audio fingerprints and SponsorBlock marks. Cues and cross-fetch only assist.',
    );
    expect(hint.text).not.toContain('LLM provider');
  });

  it('says keep content runs as Standard under None, without a warning', () => {
    expect(processingModeHint('keep_content', false)).toEqual({
      text: 'Keep content runs as Standard while the LLM provider is set to None.',
      warning: false,
    });
  });

  it('explains single-pass requires an LLM provider under None', () => {
    expect(processingModeHint('single_pass', false)).toEqual({
      text: 'Single-pass (Lite) requires an LLM provider and produces no cuts while the LLM provider is set to None.',
      warning: false,
    });
  });
});

describe('processingModeOptionLabel', () => {
  it('omits (default) when defaultMode is not provided', () => {
    expect(processingModeOptionLabel('standard')).toBe(PROCESSING_MODE_LABELS.standard);
    expect(processingModeOptionLabel('single_pass')).toBe(PROCESSING_MODE_LABELS.single_pass);
  });

  it('appends (default) only to the active default mode', () => {
    expect(processingModeOptionLabel('standard', 'standard')).toBe(`${PROCESSING_MODE_LABELS.standard} (default)`);
    expect(processingModeOptionLabel('single_pass', 'standard')).toBe(PROCESSING_MODE_LABELS.single_pass);
    expect(processingModeOptionLabel('single_pass', 'single_pass')).toBe(`${PROCESSING_MODE_LABELS.single_pass} (default)`);
    expect(processingModeOptionLabel('standard', 'single_pass')).toBe(PROCESSING_MODE_LABELS.standard);
  });
});
