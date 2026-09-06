// Fixed categorical assignment (dataviz skill: "assign hues in fixed order,
// never cycled") -- the same model always gets the same color everywhere on
// the site, and the same dataset always gets the same color everywhere.
export const MODEL_COLORS: Record<string, string> = {
  naive: "#2a78d6", // slot 1 blue
  ols: "#eb6834", // slot 2 orange
  ridge: "#1baf7a", // slot 3 aqua
  lasso: "#eda100", // slot 4 yellow
  random_forest: "#e87ba4", // slot 5 magenta
  xgboost: "#008300", // slot 6 green
  neural_net: "#4a3aa7", // slot 7 violet
};

export const DATASET_COLORS: Record<string, string> = {
  finance: "#2a78d6", // slot 1 blue
  macro: "#eb6834", // slot 2 orange
  energy: "#1baf7a", // slot 3 aqua
};

export const INK = {
  primary: "#0b0b0b",
  secondary: "#52514e",
  muted: "#898781",
  grid: "#e1e0d9",
  baseline: "#c3c2b7",
  surface: "#fcfcfb",
};

export const STATUS = {
  good: "#0ca30c",
  warning: "#fab219",
  serious: "#ec835a",
  critical: "#d03b3b",
};

export const MODEL_ORDER = ["naive", "ols", "ridge", "lasso", "random_forest", "xgboost", "neural_net"];
export const MODEL_LABELS: Record<string, string> = {
  naive: "Naive",
  ols: "OLS",
  ridge: "Ridge",
  lasso: "Lasso",
  random_forest: "Random Forest",
  xgboost: "XGBoost",
  neural_net: "Neural Net",
};

export const DATASET_ORDER = ["finance", "macro", "energy"];
export const DATASET_LABELS: Record<string, string> = {
  finance: "Finance",
  macro: "Macro",
  energy: "Energy",
};

export const EXPERIMENT_LABELS: Record<string, string> = {
  baseline: "Baseline",
  small_data: "Small data",
  feature_noise: "Feature noise",
  missing_data_10: "10% missing",
  missing_data_25: "25% missing",
  outliers: "Outliers",
  distribution_shift: "Distribution shift",
  seed_check: "Seed check",
};
