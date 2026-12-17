import type { ProcessingMode } from '../api/types';
import { PROCESSING_MODE_LABELS } from '../pages/feeds/processingMode';
import { badgeBase, tint } from './badgeStyles';

const MODE_BADGE_CONFIG: Record<ProcessingMode, { label: string; toneClass: string }> = {
  standard: { label: 'Standard', toneClass: tint.neutral },
  single_pass: { label: 'Single-pass', toneClass: tint.teal },
  keep_content: { label: 'Keep content', toneClass: tint.purple },
  skip_detection: { label: 'No detection', toneClass: tint.neutral },
  passthrough: { label: 'Pass-through', toneClass: tint.warning },
  cue_only: { label: 'Cue-only', toneClass: tint.purple },
};

// Quiet per-feed mode chip: only rendered when a feed differs from the active global default.
function ProcessingModeBadge({
  mode,
  defaultMode = 'standard',
  className = '',
}: {
  mode?: ProcessingMode;
  defaultMode?: ProcessingMode;
  className?: string;
}) {
  if (!mode || mode === defaultMode) return null;
  const config = MODE_BADGE_CONFIG[mode];
  return (
    <span
      className={`${badgeBase} shrink-0 ${config.toneClass} ${className}`}
      title={PROCESSING_MODE_LABELS[mode]}
    >
      {config.label}
    </span>
  );
}

export default ProcessingModeBadge;
