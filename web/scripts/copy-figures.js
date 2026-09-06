// Copies build artifacts Next needs to serve statically into public/ --
// run automatically before every build (see package.json "prebuild") so
// re-runs of earlier phases stay in sync without a manual copy step:
// the SHAP summary PNGs (results/figures/*_shap_summary.png, Phase 6/7)
// and the compiled paper (paper/researchbench.pdf, Phase 9).
const fs = require("fs");
const path = require("path");

const ROOT = path.join(__dirname, "..", "..");
const FIGURES_SRC = path.join(ROOT, "results", "figures");
const FIGURES_DEST = path.join(__dirname, "..", "public", "figures");

fs.mkdirSync(FIGURES_DEST, { recursive: true });
for (const file of fs.readdirSync(FIGURES_SRC).filter((f) => f.endsWith("_shap_summary.png"))) {
  fs.copyFileSync(path.join(FIGURES_SRC, file), path.join(FIGURES_DEST, file));
}

const PAPER_SRC = path.join(ROOT, "paper", "researchbench.pdf");
if (fs.existsSync(PAPER_SRC)) {
  fs.copyFileSync(PAPER_SRC, path.join(__dirname, "..", "public", "researchbench.pdf"));
}
