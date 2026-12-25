"use client";
import { useState } from "react";
import { Caption, H3, Notice, RichText } from "@/components/Bits";
import { DataTable } from "@/components/DataTable";
import { ChartCard } from "@/components/PlotlyChart";
import { Slider } from "@/components/Slider";
import { getComparison } from "@/lib/api";
import { useApp } from "@/lib/state";
import { useRemote } from "@/lib/useRemote";

export default function ModelComparison() {
  const a = useApp().meta!.assumptions;
  const [cost, setCost] = useState(Math.round(a.offer_cost));
  const [success, setSuccess] = useState(Math.round(100 * a.offer_success_rate));
  const [horizon, setHorizon] = useState(Math.round(a.value_horizon_months));
  const { data, failed } = useRemote((s) => getComparison({ offer_cost: cost, success_rate: success, horizon }, s), [cost, success, horizon]);
  const two = { gridTemplateColumns: "1fr 1fr" };
  const head = <H3>Model comparison</H3>;
  if (failed) return <>{head}<Notice kind="error">Could not load the model comparison from the API.</Notice></>;
  if (!data) return <>{head}<div className="skel" style={{ height: 380 }} /></>;
  if (data.missing) return <>{head}<Notice>Run <code>python -m src.model_tuning</code> to create the out-of-fold predictions this tab needs.</Notice></>;
  const f = data.figures;
  return (
    <>
      {head}
      <Caption>Why was this model chosen? All four tuned models are compared on the TRAINING customers using out-of-fold predictions: every customer is scored by a model that never saw them, so the comparison is honest and the test set is not involved.</Caption>
      <div className="cols" style={{ gridTemplateColumns: "1fr 1fr 1fr" }}>
        <Slider label="Offer cost ($)" min={5} max={300} step={5} value={cost} onChange={setCost} />
        <Slider label="Offer success rate (%)" min={5} max={80} value={success} onChange={setSuccess} />
        <Slider label="Value horizon (months)" min={3} max={36} value={horizon} onChange={setHorizon} />
      </div>
      <Notice kind={data.notice.kind}><RichText text={data.notice.text} /></Notice>
      <DataTable table={data.table} />
      <Caption>{data.spread_caption}</Caption>
      <div className="cols" style={two}><ChartCard fig={f.roc} /><ChartCard fig={f.pr} /></div>
      <div className="cols" style={two}><ChartCard fig={f.calibration} /><ChartCard fig={f.net} /></div>
      <H3 lg>How similar are the models?</H3>
      <div className="cols" style={two}><ChartCard fig={f.spearman} /><ChartCard fig={f.overlap} /></div>
      <Caption>High values mean the models rank customers almost the same way, which is why a simple model can match a complex one on this dataset. Learning-curve evidence (reports/figures/18_learning_curve.png) points the same way: more rows or new features, not a fancier algorithm, are what would move the numbers.</Caption>
    </>
  );
}
