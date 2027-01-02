import { computed, ref, toValue, type ComputedRef, type MaybeRefOrGetter } from 'vue'
import { message } from 'ant-design-vue'
import { runtimeLogsApi } from '../../api/runtimeLogsApi'
import {
  loadCardPrefsFromLocalCache,
  projectModuleCards,
  reorderCardPreferences,
  sanitizeCardPreferences,
  writeCardPrefsToLocalCache,
} from '../../engine/logDrawerDomain'
import type { EngineType, RoleProfile } from '../../types/console'
import type { CardPreferences, RuntimeProjectionState } from '../../types/logDrawer'

export interface UseLogDrawerCardPrefsOptions {
  activeRole: ComputedRef<RoleProfile | null>
  effectiveEngineType: MaybeRefOrGetter<EngineType>
  projectionState: MaybeRefOrGetter<RuntimeProjectionState>
  selectedCategory: MaybeRefOrGetter<string>
  onSelectedCategoryHidden: () => void | Promise<void>
}

export function useLogDrawerCardPrefs(options: UseLogDrawerCardPrefsOptions) {
  const showHiddenPreview = ref(false)
  const cardManagerOpen = ref(false)
  const draggingCardModule = ref<string | null>(null)
  const cardPrefs = ref<CardPreferences>(sanitizeCardPreferences(null))

  const all25ProjectedCards = computed(() => {
    const projection = toValue(options.projectionState)
    return projectModuleCards({
      engineType: toValue(options.effectiveEngineType),
      capabilities: projection.capabilities,
      projectionState: projection,
      cardPrefs: cardPrefs.value,
    })
  })

  const visibleNavCards = computed(() =>
    showHiddenPreview.value
      ? all25ProjectedCards.value
      : all25ProjectedCards.value.filter((c) => !c.userHidden)
  )

  const renderedCards = computed(() => {
    const selected = toValue(options.selectedCategory)
    if (selected === '全部') {
      return visibleNavCards.value
    }
    return all25ProjectedCards.value.filter((c) => c.module === selected)
  })

  const hiddenCardCount = computed(() => cardPrefs.value.hidden.length)

  function hydrateInitialCardPrefs(accountId: number, inlinePrefs?: unknown): void {
    const cachedPrefs = loadCardPrefsFromLocalCache(accountId)
    cardPrefs.value =
      cachedPrefs ??
      (inlinePrefs ? sanitizeCardPreferences(inlinePrefs) : sanitizeCardPreferences(null))
  }

  function applyAuthoritativeCardPrefs(accountId: number, authoritativePrefs: unknown): void {
    if (!authoritativePrefs) return
    cardPrefs.value = sanitizeCardPreferences(authoritativePrefs)
    writeCardPrefsToLocalCache(accountId, cardPrefs.value)
  }

  async function persistCardPrefs(next: CardPreferences, toastMsg?: string): Promise<void> {
    const role = options.activeRole.value
    if (!role) return
    const cleaned = sanitizeCardPreferences(next)
    cardPrefs.value = cleaned
    writeCardPrefsToLocalCache(role.id, cleaned)

    const selected = toValue(options.selectedCategory)
    if (selected !== '全部' && cleaned.hidden.includes(selected)) {
      void options.onSelectedCategoryHidden()
    }

    try {
      const saved = await runtimeLogsApi.saveCardPrefs(role.id, cleaned)
      cardPrefs.value = sanitizeCardPreferences(saved)
      writeCardPrefsToLocalCache(role.id, cardPrefs.value)
      if (toastMsg) {
        message.success(toastMsg)
      }
    } catch (err) {
      message.error(err instanceof Error ? err.message : '持久化卡片排序偏好失败')
    }
  }

  function handleCardDragStart(moduleName: string): void {
    draggingCardModule.value = moduleName
  }

  async function handleInlineCardDrop(targetModule: string): Promise<void> {
    if (!draggingCardModule.value || draggingCardModule.value === targetModule) return
    const reordered = reorderCardPreferences(cardPrefs.value, draggingCardModule.value, targetModule)
    draggingCardModule.value = null
    await persistCardPrefs(reordered, '已保存模块卡片拖拽顺序')
  }

  return {
    cardPrefs,
    showHiddenPreview,
    cardManagerOpen,
    draggingCardModule,
    all25ProjectedCards,
    visibleNavCards,
    renderedCards,
    hiddenCardCount,
    hydrateInitialCardPrefs,
    applyAuthoritativeCardPrefs,
    persistCardPrefs,
    handleCardDragStart,
    handleInlineCardDrop,
  }
}
