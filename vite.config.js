import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Relative asset URLs also work under a GitHub Pages repository subpath.
export default defineConfig({
  plugins: [react()],
  base: './',
});
