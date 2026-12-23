import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The API shares the page's origin, so its session cookie can stay strict and http-only.
const proxy = {
  "/api": {
    target: process.env.API_URL ?? "http://127.0.0.1:8000",
    rewrite: (path: string) => path.replace(/^\/api/, ""),
  },
};

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { proxy },
  preview: { proxy },
  test: { include: ["src/**/*.test.ts"] },
});
