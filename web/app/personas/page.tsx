"use client";
import { useState } from "react";
import { Caption, Expander, H3, Metric, Notice } from "@/components/Bits";
import { DataTable } from "@/components/DataTable";
import { ChartCard } from "@/components/PlotlyChart";
import { Slider } from "@/components/Slider";
import { downloadPersonas, getPersonas, getSilhouette } from "@/lib/api";
import { useApp } from "@/lib/state";
import { useRemote } from "@/lib/useRemote";

export default function Personas() {
  const { chosen } = useApp();
  const [k, setK] = useState(5);
  const [open, setOpen] = useState(false);
  const { data, failed } = useRemote((s) => getPersonas({ k, customer_id: chosen }, s), [k, chosen], !!chosen);
  const sil = useRemote((s) => getSilhouette(s), [], open);
  const head = (<>
    <H3>Customer personas</H3>
    <Caption>Groups of similar customers found by KMeans on customer attributes (tenure, bill, contract, services, payment method, household). The clustering never sees churn: churn rate and revenue at risk are measured afterwards for each group. Names are generated from each group&apos;s average profile. Personas depend on the number of groups and on the method, so treat them as a way to describe the customer base, not as natural types. Revenue at risk uses in-sample model scores for active customers, so it is slightly optimistic.</Caption>
    <Slider label="Number of groups" min={3} max={8} value={k} onChange={setK} /></>);
  if (failed) return <>{head}<Notice kind="error">Could not load the personas from the API.</Notice></>;
  if (!data) return <>{head}<div className="skel" style={{ height: 380 }} /></>;
  const f = data.figures, c = data.customer;
  const two = { gridTemplateColumns: "1fr 1fr" };
  return (
    <>
      {head}
      <Expander title="How many groups? (silhouette score)" onOpen={() => setOpen(true)}>
        {sil.data ? <ChartCard fig={sil.data.figure} /> : <div className="skel" style={{ height: 300 }} />}
        <Caption>Higher means better-separated groups; values near 0 mean groups overlap. Mixed numeric and category data usually gives modest scores, so use this as a guide, not a verdict. Pick the count that gives groups you can describe and act on.</Caption>
      </Expander>
      <H3 lg>The groups</H3>
      <DataTable table={data.table} />
      <Caption>Overall churn rate: {data.overall}%. Groups are numbered by churn rate, highest first. Suggested focus comes from simple rules on the group&apos;s profile (the same ideas as the Retention Advisor). They are starting points to test, not proven actions.</Caption>
      <div className="cols" style={two}><ChartCard fig={f.churn} /><ChartCard fig={f.revenue} /></div>
      <ChartCard fig={f.bubble} />
      <ChartCard fig={f.heatmap} />
      <H3 lg>{c.title}</H3>
      <div className="cols" style={{ gridTemplateColumns: "1fr 1fr 1fr" }}>
        <div><div className="soft-lbl">Persona</div><div style={{ fontSize: "1.15rem", fontWeight: 600 }}>{c.persona}</div></div>
        <Metric label="Group churn rate" value={c.churn_rate} />
        <Metric label="Group size" value={c.size} />
      </div>
      <Caption>Suggested focus for this group (rule-based): {c.focus}</Caption>
      <div className="cols"><button className="btn auto" onClick={() => downloadPersonas(k, chosen)}>⬇ Download customers with their persona (CSV)</button></div>
    </>
  );
}
