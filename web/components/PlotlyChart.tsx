"use client";
import dynamic from "next/dynamic";
import type { Figure } from "@/lib/api";

// plotly.js is large and browser-only, so load it on demand and never on the server.
const Plot = dynamic(async () => {
  const [{ default: createPlotlyComponent }, plotly] = await Promise.all([
    import("react-plotly.js/factory"), import("plotly.js-dist-min"),
  ]);
  return createPlotlyComponent((plotly as any).default ?? plotly);
}, { ssr: false, loading: () => <div className="skel" style={{ height: 380 }} /> });

export function ChartCard({ fig }: { fig: Figure | undefined }) {
  const height = fig?.layout?.height ?? 380;
  if (!fig) return <div className="chart-card chart-ph" style={{ height }}>Chart unavailable for this selection</div>;
  const { width: _w, height: _h, ...layout } = fig.layout;       // width follows the card, like use_container_width
  return (
    <div className="chart-card">
      <Plot data={fig.data} layout={{ ...layout, autosize: true, height }} config={{ displayModeBar: false, responsive: true }}
        useResizeHandler style={{ width: "100%", height }} />
    </div>
  );
}
