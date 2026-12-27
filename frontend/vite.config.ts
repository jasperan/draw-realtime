import { defineConfig } from 'vite';
import { svelte } from '@sveltejs/vite-plugin-svelte';

export default defineConfig({
  plugins: [svelte()],
  build: {
    outDir: 'build'
  },
  server: {
    proxy: {
      '/ws': { target: 'ws://localhost:7860', ws: true },
      '/api': {
        target: 'http://localhost:7860',
        ws: true
      }
    }
  }
});
