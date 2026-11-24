import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev: Vite on 127.0.0.1:5173, /api proxied to the FastAPI server (scripts/serve_ui.py).
export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
  // local app: one ~600 kB bundle is fine, no code splitting needed
  build: { outDir: "dist", emptyOutDir: true, chunkSizeWarningLimit: 1000 },
});
