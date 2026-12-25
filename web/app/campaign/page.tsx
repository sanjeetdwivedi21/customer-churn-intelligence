"use client";
import { useState } from "react";
import { Caption, Metric, Notice, RoiKpi, Section, TabHead } from "@/components/Bits";
import { DataTable } from "@/components/DataTable";
import { ChartCard } from "@/components/PlotlyChart";
import { Slider } from "@/components/Slider";
import { downloadCampaign, getCampaign } from "@/lib/api";
import { useApp } from "@/lib/state";
import { useRemote } from "@/lib/useRemote";

export default function Campaign() {
  const { filters, meta } = useApp();
  const a = meta!.assumptions;
  const [roiCost, setRoiCost] = useState(25);
  const [roiSave, setRoiSave] = useState(30);
  const [pool, setPool] = useState<"test" | "all">("test");
  const [cost, setCost] = useState(Math.round(a.offer_cost));
  const [success, setSuccess] = useState(Math.round(100 * a.offer_success_rate));
  const [horizon, setHorizon] = useState(Math.round(a.value_horizon_months));
  const [threshold, setThreshold] = useState(meta!.threshold);

  const query = { filters: filters!, roi_offer_cost: roiCost, roi_save_rate: roiSave, pool, offer_cost: cost,
    success_rate: success, horizon, threshold };
  const { data, failed } = useRemote((s) => getCampaign(query, s), [JSON.stringify(query)], !!filters);

  const head = (
    <TabHead title="Retention Campaign">
      Prioritize high-risk active customers, model intervention budget vs. expected revenue saved, and export target lists.
    </TabHead>
  );
  const two = { gridTemplateColumns: "1fr 1fr" };
  return (
    <>
      {head}
      <Section title="Retention ROI & budget" subtitle="Plan campaign economics before launch" />
      <div className="cols" style={two}>
        <Slider label="Offer cost per customer ($)" min={0} max={200} step={5} value={roiCost} onChange={setRoiCost} />
        <Slider label="Expected save rate (%)" min={0} max={100} step={5} value={roiSave} onChange={setRoiSave} />
      </div>
      {failed && <Notice kind="error">Could not load the campaign numbers from the API.</Notice>}
      {!data && !failed && <div className="skel" style={{ height: 380 }} />}
      {data && (
        <>
          <div className="cols" style={{ gridTemplateColumns: "repeat(4, 1fr)" }}>
            {data.roi.kpis.map((k) => <RoiKpi key={k.label} {...k} />)}
          </div>
          <Section title="Priority outreach list" subtitle="High-risk customers by annual value at risk" />
          {data.roi.priority ? (
            <>
              <DataTable table={data.roi.priority} />
              <div className="cols"><button className="btn auto" onClick={() => downloadCampaign(filters!)}>⬇ Download campaign CSV</button></div>
            </>
          ) : <Notice>No high-risk active customers in the current filter.</Notice>}

          <h3 className="md-h3">Campaign simulator</h3>
          <Caption>Change the business assumptions and see what a retention campaign would be worth. This only re-prices the model&apos;s predictions. It does not retrain the model or change its saved threshold. Offer cost, success rate and horizon are assumptions, not facts from the dataset.</Caption>
          <div className="mfield">
            <label>Customers to evaluate</label>
            <div className="radio-row" role="radiogroup">
              {([["test", "Held-out test set (honest, small groups)"], ["all", "All customers (in-sample, optimistic, larger groups)"]] as const).map(([k, text]) => (
                <label key={k} className="radio"><input type="radio" name="cpool" checked={pool === k} onChange={() => setPool(k)} /><span>{text}</span></label>
              ))}
            </div>
          </div>
          <div className="cols" style={{ gridTemplateColumns: "repeat(4, 1fr)" }}>
            <Slider label="Offer cost ($)" min={5} max={300} step={5} value={cost} onChange={setCost} />
            <Slider label="Offer success rate (%)" min={5} max={80} value={success} onChange={setSuccess} />
            <Slider label="Value horizon (months)" min={3} max={36} value={horizon} onChange={setHorizon} />
            <Slider label="Probability threshold" min={0.05} max={0.95} step={0.01} value={threshold} onChange={setThreshold} format={(v) => v.toFixed(2)} />
          </div>
          <div className="cols" style={{ gridTemplateColumns: "repeat(5, 1fr)" }}>
            {data.metrics.map((m) => <Metric key={m.label} {...m} />)}
          </div>
          {data.notices.map((n) => <Notice key={n.text} kind={n.kind}>{n.text}</Notice>)}
          <ChartCard fig={data.figure} />
          <h3 className="md-h3 lg">Strategies compared</h3>
          <DataTable table={data.strategies} />
          <Caption>Group: {data.group.customers.toLocaleString("en-US")} customers, {data.group.churned.toLocaleString("en-US")} churned. The best threshold is found on this same group, so its result is slightly optimistic. The saved model&apos;s threshold was chosen on training data only. The expected-value rule contacts a customer when probability x success rate x monthly charge x horizon exceeds the offer cost.</Caption>
        </>
      )}
    </>
  );
}
