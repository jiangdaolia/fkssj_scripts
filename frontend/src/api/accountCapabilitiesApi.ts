import type { CapabilityStatus, EngineType } from '../types/console'
import type { AccountCapabilitiesPayload } from '../types/desiredConfig'
import { parseJsonOrThrow } from './httpClient'

export async function fetchAccountCapabilities(
  accountId: number,
  fetcher: typeof fetch = globalThis.fetch
): Promise<AccountCapabilitiesPayload & { capabilities: Record<string, CapabilityStatus> }> {
  const resp = await fetcher(`/api/game-accounts/${accountId}/capabilities`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
  })
  const raw = await parseJsonOrThrow<AccountCapabilitiesPayload & Record<string, any>>(resp)
  const cards = (raw.logCards ?? raw.capabilities ?? {}) as Record<string, CapabilityStatus>
  return {
    ...raw,
    accountId: raw.accountId ?? accountId,
    engineType: (raw.engineType ?? 'mock') as EngineType,
    logCards: cards,
    capabilities: cards,
  }
}
