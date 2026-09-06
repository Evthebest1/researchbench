import type { Metadata } from "next";
import Nav from "@/components/Nav";
import "./globals.css";

export const metadata: Metadata = {
  title: "ResearchBench",
  description:
    "A comparative framework for statistical and machine-learning methods in probabilistic time-series forecasting.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen font-sans antialiased">
        <Nav />
        <main className="mx-auto max-w-6xl px-4 py-10">{children}</main>
        <footer className="mx-auto max-w-6xl px-4 py-10 text-xs text-[var(--ink-muted)]">
          ResearchBench — Evan Budd, Mines-PSL × Albert School. Independent research project, 2026–2027.
        </footer>
      </body>
    </html>
  );
}
