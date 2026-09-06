// Copies the SHAP summary PNGs (results/figures/*_shap_summary.png) into
// public/ so Next can serve them statically -- run automatically before
// every build (see package.json "prebuild") so a re-run of Phase 6/7 stays
// in sync without a manual copy step.
const fs = require("fs");
const path = require("path");

const SRC = path.join(__dirname, "..", "..", "results", "figures");
const DEST = path.join(__dirname, "..", "public", "figures");

fs.mkdirSync(DEST, { recursive: true });
for (const file of fs.readdirSync(SRC).filter((f) => f.endsWith("_shap_summary.png"))) {
  fs.copyFileSync(path.join(SRC, file), path.join(DEST, file));
}
