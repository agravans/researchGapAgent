/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        'sidebar': '#171717',
        'sidebar-hover': '#2a2a2a',
        'main-bg': '#212121',
        'input-bg': '#2f2f2f',
        'border-color': '#3a3a3a',
        'accent': '#10a37f',
        'accent-hover': '#0d8a6a',
      },
    },
  },
  plugins: [],
}
