export const NAV_GROUPS: { group: string; pages: string[] }[] = [
  { group: "OVERVIEW", pages: ["Executive Overview", "Customer Analytics", "Subgroups"] },
  { group: "DECISIONING", pages: ["Churn Prediction", "Explainable AI", "AI Retention Advisor", "What-if", "Campaign"] },
  { group: "MODEL & DATA", pages: ["Upload & Score", "Model Comparison", "Survival & Value", "Model Card", "Personas", "Reports", "Monitoring"] },
];
export const slugOf = (page: string) =>
  page === "Executive Overview" ? "" : page.toLowerCase().replace(/&/g, "and").replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
export const hrefOf = (page: string) => `/${slugOf(page)}`;
export const ALL_PAGES = NAV_GROUPS.flatMap((g) => g.pages);
