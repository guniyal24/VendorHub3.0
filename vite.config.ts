import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [],   

  root: 'public',
  publicDir: false,

  server: {
    host: '0.0.0.0',
    port: 5173,
  },

  build: {
    outDir: '../dist',
    emptyOutDir: true,
  },
})
