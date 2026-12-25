"use client";
import { ChartCard } from "@/components/PlotlyChart";
import { Section, TabHead } from "@/components/Bits";
import { getAnalytics } from "@/lib/api";
import { useApp } from "@/lib/state";
import { useRemote } from "@/lib/useRemote";

export default function CustomerAnalytics() {
  const { filters } = useApp();
  const { data, failed } = useRemote((signal) => getAnalytics(filters!, signal), [filters], !!filters);
  const head = (
    <TabHead title="Customer Analytics">
      Deep-dive behavior, tenure patterns, service adoption, and billing trends across customer cohorts. Compare how
      churn concentrates across contracts, payment methods, and add-on services.
    </TabHead>
  );
  if (failed) return <>{head}<div className="alert error">Could not load the analytics from the API.</div></>;
  if (!data?.figures) return <>{head}<div className="skel" style={{ height: 380 }} /></>;
  const f = data.figures;
  const two = { gridTemplateColumns: "1fr 1fr" };
  return (
    <>
      {head}
      <Section title="Distribution & segments" subtitle="How churn spreads across the base" />
      <div className="cols" style={two}><ChartCard fig={f.heatmap} /><ChartCard fig={f.distribution} /></div>
      <ChartCard fig={f.scatter} />
      <Section title="Service & billing signals" subtitle="Churn by plan, payment and tenure" />
      <div className="cols" style={two}><ChartCard fig={f.internet} /><ChartCard fig={f.payment} /></div>
      <div className="cols" style={two}><ChartCard fig={f.tenure_band} /><ChartCard fig={f.tenure_curve} /></div>
      <ChartCard fig={f.revenue} />
    </>
  );
}
