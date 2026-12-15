import { registerDedicatedSubEditor } from '../subEditorRegistry'
import CityWarFleetsSubEditor from './CityWarFleetsSubEditor.vue'
import FormationPlansSubEditor from './FormationPlansSubEditor.vue'
import HeroSupplyPuzzleSubEditor from './HeroSupplyPuzzleSubEditor.vue'
import HostingTimeSubEditor from './HostingTimeSubEditor.vue'
import TaskPrioritiesSubEditor from './TaskPrioritiesSubEditor.vue'
import UltraTrialSubEditor from './UltraTrialSubEditor.vue'

let registered = false

export function registerAllDedicatedSubEditors(): void {
  if (registered) return
  registerDedicatedSubEditor('hostingTime', HostingTimeSubEditor)
  registerDedicatedSubEditor('taskPriorities', TaskPrioritiesSubEditor)
  registerDedicatedSubEditor('formations', FormationPlansSubEditor)
  registerDedicatedSubEditor('supplyHeroes', HeroSupplyPuzzleSubEditor)
  registerDedicatedSubEditor('cityWarOrders', CityWarFleetsSubEditor)
  registerDedicatedSubEditor('trialPlans', UltraTrialSubEditor)
  registered = true
}
