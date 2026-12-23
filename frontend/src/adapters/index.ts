import type { FirelineDataAdapter } from './FirelineDataAdapter';
import { HttpFirelineAdapter } from './HttpFirelineAdapter';

let singleton: FirelineDataAdapter | null = null;

/**
 * Returns the authoritative live backend adapter.
 * No silent fallback to StaticFixtureAdapter is ever performed.
 */
export function getFirelineAdapter(): FirelineDataAdapter {
  if (!singleton) {
    singleton = new HttpFirelineAdapter();
  }
  return singleton;
}

export type { FirelineDataAdapter } from './FirelineDataAdapter';
