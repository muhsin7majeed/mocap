import { defineConfig } from "vite";
export default defineConfig({ base: "./", server: { port: 5177, host: "127.0.0.1", proxy: { "/api": "http://127.0.0.1:5178" } }, build: { target: "es2023", chunkSizeWarningLimit: 1500 }, worker: { format: "es" } });
