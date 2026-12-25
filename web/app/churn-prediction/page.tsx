"use client";
import { CStrip, Caption, Driver, Kpi, Notice, TabHead, money } from "@/components/Bits";
import { ChartCard } from "@/components/PlotlyChart";
import { getPrediction } from "@/lib/api";
import { useApp } from "@/lib/state";
import { useRemote } from "@/lib/useRemote";

export default function ChurnPrediction() {
  const { chosen } = useApp();
  const { data, failed } = useRemote((s) => getPrediction(chosen, s), [chosen], !!chosen);
  const head = (
    <TabHead title="Churn Prediction">
      Individual churn risk score, projected monthly revenue at risk, and primary risk factors for the selected customer.
    </TabHead>
  );
  if (failed) return <>{head}<Notice kind="error">Could not load this customer from the API.</Notice></>;
  if (!data) return <>{head}<div className="skel" style={{ height: 300 }} /></>;
  const f = data.facts;
  return (
    <>
      {head}
      <CStrip s={data.strip} />
      <Caption>MODEL PREDICTION (statistical model)</Caption>
      <div className="cols" style={{ gridTemplateColumns: "1fr 1fr" }}>
        <ChartCard fig={data.figures.gauge} />
        <div className="stack">
          <div className="cols" style={{ gridTemplateColumns: "1fr 1fr" }}>
            <Kpi label="Monthly charge" value={money(f.monthly_charges)} sub="current bill" color="#0D9488"
              insight={`${f.profile.contract} · ${f.profile.tenure_months}mo tenure`} />
            <Kpi label="Revenue at risk" value={money(f.revenue_at_risk)} sub="per month, estimate" color="#DC2626"
              insight={`${(f.churn_probability * 100).toFixed(0)}% churn probability`} />
          </div>
          <div className="spacer" />
          <p className="bold-line">Main factors raising the risk</p>
          <div>
            {f.drivers_up.length ? f.drivers_up.map((d) => <Driver key={d.feature} up>{d.description}</Driver>)
              : <Driver up>None above the impact threshold</Driver>}
            {f.drivers_down.map((d) => (
              <Driver key={d.feature} up={false}>{d.description} <i style={{ color: "var(--muted)" }}>(lowers risk)</i></Driver>
            ))}
          </div>
        </div>
      </div>
      <Caption>Risk tiers: Medium at {data.medium.toFixed(2)} or above, High at {data.high.toFixed(2)} or above.</Caption>
      {data.strip.churned && <Notice>This customer has already churned in the dataset.</Notice>}
    </>
  );
}
