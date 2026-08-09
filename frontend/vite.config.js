import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The dashboard talks directly to the FastAPI server on :8000 (CORS is
// enabled on the backend), so no proxy is required. The dev server serves
// the React app on :5173.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    host: '0.0.0.0',
  },
})
