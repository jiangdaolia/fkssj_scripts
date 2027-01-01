import path from 'node:path'
import { fileURLToPath } from 'node:url'
import vue from '@vitejs/plugin-vue'
import { defineConfig } from 'vitest/config'

const __dirname = path.dirname(fileURLToPath(import.meta.url))

export default defineConfig({
  plugins: [vue()],
  resolve: {
    alias: {
      '@assets': path.resolve(__dirname, '../backend/assets'),
    },
  },
  server: {
    host: '127.0.0.1',
    port: 5173,
    strictPort: false,
    fs: {
      allow: [path.resolve(__dirname, '..')],
    },
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
  },
  test: {
    environment: 'node',
    include: ['src/__tests__/**/*.test.ts'],
    // 在内存渲染器中挂载 Vue 组件时使用客户端模板编译。
    testTransformMode: {
      web: [
        path.resolve(__dirname, 'src/__tests__/consoleStartupRuntime.test.ts'),
        path.resolve(__dirname, 'src/__tests__/backendHealthGuard.test.ts'),
        path.resolve(__dirname, 'src/__tests__/logDrawerDomain.test.ts'),
        path.resolve(__dirname, 'src/__tests__/schedulerOverviewUi.test.ts'),
        path.resolve(__dirname, 'src/__tests__/tradePortCardUi.test.ts'),
        path.resolve(__dirname, 'src/__tests__/worldOverviewSectionUi.test.ts'),
        path.resolve(__dirname, 'src/__tests__/configFieldControlLockedSwitch.test.ts'),
        path.resolve(__dirname, 'src/__tests__/consoleCodeObjectHygiene.test.ts'),
        path.resolve(__dirname, 'src/__tests__/fieldCapabilitiesAndFilterUi.test.ts'),
        path.resolve(__dirname, 'src/__tests__/waveLogPanel.test.ts'),
        path.resolve(__dirname, 'src/__tests__/dedicatedSubEditorsWiring.test.ts'),
      ],
    },
  },
})
