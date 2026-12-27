/** @type {import('tailwindcss').Config} */
export default {
  darkMode: ["class"],
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        background: "#070b14",
        surface: "#0d1322",
        panel: "#11192c",
        border: "#1e293b",
        accent: "#3b82f6",
      },
    },
  },
  plugins: [],
};

