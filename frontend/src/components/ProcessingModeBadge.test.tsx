import { describe, it, expect } from 'vitest';
import { render, screen } from '@testing-library/react';
import ProcessingModeBadge from './ProcessingModeBadge';
import { PROCESSING_MODE_LABELS } from '../pages/feeds/processingMode';

describe('ProcessingModeBadge', () => {
  it('renders nothing when mode is absent or matches defaultMode', () => {
    const { container, rerender } = render(<ProcessingModeBadge />);
    expect(container.firstChild).toBeNull();

    rerender(<ProcessingModeBadge mode="standard" />);
    expect(container.firstChild).toBeNull();

    rerender(<ProcessingModeBadge mode="single_pass" defaultMode="single_pass" />);
    expect(container.firstChild).toBeNull();
  });

  it('renders a compact chip with full label tooltip when mode differs from defaultMode', () => {
    const { rerender } = render(<ProcessingModeBadge mode="single_pass" defaultMode="standard" />);
    const singlePass = screen.getByText('Single-pass');
    expect(singlePass.getAttribute('title')).toBe(PROCESSING_MODE_LABELS.single_pass);

    rerender(<ProcessingModeBadge mode="standard" defaultMode="single_pass" />);
    const standard = screen.getByText('Standard');
    expect(standard.getAttribute('title')).toBe(PROCESSING_MODE_LABELS.standard);
  });
});
