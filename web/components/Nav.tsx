"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [
  { href: "/", label: "Home" },
  { href: "/research-question", label: "Research Question" },
  { href: "/methodology", label: "Methodology" },
  { href: "/datasets", label: "Datasets" },
  { href: "/models", label: "Models" },
  { href: "/results", label: "Results" },
  { href: "/calibration", label: "Calibration" },
  { href: "/robustness", label: "Robustness" },
  { href: "/significance", label: "Significance" },
  { href: "/interpretability", label: "Interpretability" },
  { href: "/findings", label: "Findings" },
  { href: "/reproducibility", label: "Reproducibility" },
  { href: "/paper", label: "Paper" },
];

export default function Nav() {
  const pathname = usePathname();
  return (
    <header className="sticky top-0 z-10 border-b border-[var(--grid)] bg-[var(--surface)]/95 backdrop-blur">
      <div className="mx-auto max-w-6xl px-4 py-3">
        <div className="flex items-baseline justify-between gap-4">
          <Link href="/" className="text-sm font-semibold tracking-tight">
            ResearchBench
          </Link>
        </div>
        <nav className="mt-2 -mb-px flex flex-wrap gap-x-4 gap-y-1 overflow-x-auto text-sm">
          {LINKS.map((link) => {
            const active = pathname === link.href;
            return (
              <Link
                key={link.href}
                href={link.href}
                className={
                  "whitespace-nowrap border-b-2 pb-2 pt-1 transition-colors " +
                  (active
                    ? "border-[#2a78d6] text-[#2a78d6] font-medium"
                    : "border-transparent text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]")
                }
              >
                {link.label}
              </Link>
            );
          })}
        </nav>
      </div>
    </header>
  );
}
