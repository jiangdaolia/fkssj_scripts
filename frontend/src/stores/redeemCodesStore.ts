import { reactive } from 'vue'
import { message } from 'ant-design-vue'
import {
  redeemCodesApi,
  type BatchRegisterRedeemPayload,
  type UpdateRedeemCodePayload,
} from '../api/redeemCodesApi'
import type {
  BatchRegisterRedeemResult,
  IneligibleRedeemAccount,
  RedeemCodeEntry,
} from '../types/console'
import { triggerFastPollingBurst } from './rolePollingStore'

export const redeemCodesStore = reactive({
  redeemCodes: [] as RedeemCodeEntry[],
  ineligibleRedeemAccounts: [] as IneligibleRedeemAccount[],
  redeemLoading: false,
  redeemDrawerOpen: false,
})

export async function loadRedeemCodes(): Promise<void> {
  redeemCodesStore.redeemLoading = true
  try {
    const pool = await redeemCodesApi.listRedeemCodes()
    redeemCodesStore.redeemCodes = pool.items
    redeemCodesStore.ineligibleRedeemAccounts = pool.ineligibleAccounts
  } catch (err) {
    message.error(err instanceof Error ? err.message : '读取全局游戏兑换码池失败')
  } finally {
    redeemCodesStore.redeemLoading = false
  }
}

export async function registerBatchRedeemCodes(
  payload: BatchRegisterRedeemPayload
): Promise<BatchRegisterRedeemResult> {
  const result = await redeemCodesApi.batchRegisterRedeemCodes(payload)
  await loadRedeemCodes()
  triggerFastPollingBurst()
  return result
}

export async function patchRedeemCodeItem(
  codeId: number,
  payload: UpdateRedeemCodePayload
): Promise<RedeemCodeEntry> {
  const updated = await redeemCodesApi.updateRedeemCode(codeId, payload)
  await loadRedeemCodes()
  triggerFastPollingBurst()
  return updated
}

export async function retrySingleRoleRedeem(
  codeId: number,
  accountId: number
): Promise<RedeemCodeEntry> {
  const updated = await redeemCodesApi.retryAccountRedeemCode(codeId, accountId)
  await loadRedeemCodes()
  triggerFastPollingBurst()
  return updated
}

export async function removeRedeemCodeItem(codeId: number): Promise<void> {
  await redeemCodesApi.deleteRedeemCode(codeId)
  await loadRedeemCodes()
}
