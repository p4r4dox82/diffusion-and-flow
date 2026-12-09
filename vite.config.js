import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { fileURLToPath } from 'node:url';

// Relative asset URLs also work under a GitHub Pages repository subpath.
export default defineConfig({
  plugins: [react({ jsxImportSource: 'site-i18n' })],
  resolve: { alias: {
    'site-i18n/jsx-runtime': fileURLToPath(new URL('./src/i18n/jsx-runtime.js', import.meta.url)),
    'site-i18n/jsx-dev-runtime': fileURLToPath(new URL('./src/i18n/jsx-runtime.js', import.meta.url)),
  } },
  optimizeDeps: { exclude: ['site-i18n/jsx-runtime', 'site-i18n/jsx-dev-runtime'] },
  base: './',
});
