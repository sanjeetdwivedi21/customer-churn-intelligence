"use client";
import { useRouter } from "next/navigation";
import { ChartCard } from "@/components/PlotlyChart";
import { Kpi, Section, TabHead } from "@/components/Bits";
import { getOverview } from "@/lib/api";
import { useRemote } from "@/lib/useRemote";
import { hrefOf } from "@/lib/nav";
import { useApp } from "@/lib/state";

const money = (n: number, d = 0) => "$" + n.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const int = (n: number) => n.toLocaleString("en-US");

export default function ExecutiveOverview() {
  const { filters } = useApp();
  const router = useRouter();
  const { data, failed } = useRemote((signal) => getOverview(filters!, signal), [filters], !!filters);

  const head = (
    <TabHead title="Executive Overview">
      High-level portfolio performance, churn risk distribution, and monthly revenue at risk across active customer
      segments. Use this view to spot high-exposure cohorts quickly and jump into targeted retention actions.
    </TabHead>
  );
  if (failed) return <>{head}<div className="alert error">Could not load the overview from the API.</div></>;
  if (!data || !("kpis" in data)) return <>{head}<div className="skel" style={{ height: 380 }} /></>;
  const k = data.kpis, f = data.figures;

  return (
    <>
      {head}
      <Section title="Portfolio snapshot" subtitle="Active customers in the current filter" />
      <div className="cols" style={{ gridTemplateColumns: "repeat(5, 1fr)" }}>
        <Kpi label="Total customers" value={int(k.total)} sub="in current filter" color="#0D9488" insight={`${k.pct_base.toFixed(0)}% of full base`} />
        <Kpi label="Churned" value={int(k.churned)} sub="already left" color="#DC2626" insight={`${k.churn_rate.toFixed(1)}% of segment`} />
        <Kpi label="Churn rate" value={`${k.churn_rate.toFixed(1)}%`} sub="churned / total" color="#D97706" insight={`${int(k.churned)} customers lost`} />
        <Kpi label="High-risk active" value={int(k.high_risk)} sub="can still be retained" color="#DC2626" insight={`${k.high_risk_share.toFixed(1)}% of active base`} />
        <Kpi label="Revenue at risk" value={money(k.revenue_at_risk)} sub="monthly, probability × charge" color="#D97706" insight={`Avg ${money(k.avg_high_revenue, 2)} / user`} />
      </div>
      <p className="caption">High-risk and revenue at risk cover ACTIVE customers. Scores for customers the model was trained on are slightly optimistic.</p>

      <Section title="Risk & revenue mix" subtitle="Where the exposure concentrates" />
      <div className="cols" style={{ gridTemplateColumns: "1fr 2fr" }}>
        <ChartCard fig={f.risk_donut} />
        <ChartCard fig={f.revenue_treemap} />
      </div>
      <p className="caption">High-risk segment actions</p>
      <div className="cols" style={{ gridTemplateColumns: "1.2fr 1.6fr 2.2fr" }}>
        <button className="btn" onClick={() => router.push(hrefOf("Campaign"))}>Target →</button>
        <button className="btn" onClick={() => router.push(hrefOf("What-if"))}>Simulate actions →</button>
      </div>

      <Section title="Lift & segments" subtitle="Model ranking quality and contract effect" />
      <div className="cols" style={{ gridTemplateColumns: "1fr 1fr" }}>
        <ChartCard fig={f.gain_curve} />
        <ChartCard fig={f.contract_churn} />
      </div>
      <p className="caption">Gain curve is computed on all customers in the filter, so it is slightly optimistic (the honest test-set result is in reports/model_evaluation.md).</p>
    </>
  );
}
