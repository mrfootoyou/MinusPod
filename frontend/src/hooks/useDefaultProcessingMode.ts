import { useQuery } from '@tanstack/react-query';
import { getSettings } from '../api/settings';
import type { ProcessingMode, Settings } from '../api/types';

export function resolveDefaultProcessingMode(
  settings: Pick<Settings, 'defaultProcessingMode'> | undefined,
): ProcessingMode {
  return settings?.defaultProcessingMode ?? 'standard';
}

export function useDefaultProcessingMode(): ProcessingMode {
  const { data } = useQuery({ queryKey: ['settings'], queryFn: getSettings });
  return resolveDefaultProcessingMode(data);
}
