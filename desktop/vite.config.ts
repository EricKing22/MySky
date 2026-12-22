import path from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  base: "./",
  build: {
    outDir: "dist",
    emptyOutDir: true,
    rollupOptions: {
      input: {
        hud: path.resolve(__dirname, "hud.html"),
        settings: path.resolve(__dirname, "settings.html"),
        trace: path.resolve(__dirname, "trace.html"),
        overlay: path.resolve(__dirname, "overlay.html"),
      },
    },
  },
});
