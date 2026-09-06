export default function PaperPage() {
  return (
    <div className="max-w-3xl space-y-4">
      <h1 className="text-2xl font-semibold tracking-tight">Research Paper</h1>
      <p className="text-sm text-[var(--ink-secondary)]">
        IEEE-style write-up: methodology, results, hypothesis-by-hypothesis discussion, limitations, and future work.
        Every number it cites comes from the same tracked results files as the pages on this site.{" "}
        <a href="/researchbench.pdf" className="underline" target="_blank" rel="noopener noreferrer">
          Open in a new tab
        </a>
        .
      </p>
      <div className="card overflow-hidden" style={{ height: "80vh" }}>
        <iframe src="/researchbench.pdf" title="ResearchBench paper" className="h-full w-full" />
      </div>
    </div>
  );
}
