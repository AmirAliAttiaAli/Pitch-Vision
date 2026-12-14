import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        pitch: {
          900: "#0b2e19",
          800: "#144828",
          700: "#1d6338",
          500: "#10b981",
        },
      },
    },
  },
  plugins: [],
};

export default config;
