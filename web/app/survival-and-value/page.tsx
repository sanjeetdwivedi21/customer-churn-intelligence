"use client";
import { useState } from "react";
import { Caption, H3, Metric, Notice } from "@/components/Bits";
import { DataTable } from "@/components/DataTable";
import { ChartCard } from "@/components/PlotlyChart";
import { Select } from "@/components/Select";
import { Slider } from "@/components/Slider";
import { getSurvival } from "@/lib/api";
import { useApp } from "@/lib/state";
import { useRemote } from "@/lib/useRemote";

const GROUPS = ["Contract", "Internet service", "Payment method", "Senior citizen", "Dependents"];

export default function SurvivalValue() {
  const { chosen } = useApp();
  const [group, setGroup] = useState(0);
  const [horizon, setHorizon] = useState(12);
  const { data, failed } = useRemote((s) => getSurvival({ group: GROUPS[group], horizon, customer_id: chosen }, s),
    [group, horizon, chosen], !!chosen);
  const head = (<>
    <H3>Survival and customer value</H3>
    <Caption>How long do customers stay, and what is an active customer worth over the next months? Method: Kaplan-Meier with tenure as the time and churn as the event; customers who have not churned are counted up to their current tenure. The Telco dataset describes churn as &apos;left within the last month&apos;, which does not strictly fit this design, so treat the curves as a descriptive illustration, not a forecast. Values are revenue, not profit, and are not discounted.</Caption>
    <div className="cols" style={{ gridTemplateColumns: "1fr 2fr" }}>
      <Select id="surv-group" label="Compare by" value={group} options={GROUPS} onChange={setGroup} />
      <Slider label="Value horizon (months)" min={3} max={36} value={horizon} onChange={setHorizon} />
    </div></>);
  if (failed) return <>{head}<Notice kind="error">Could not load the survival analysis from the API.</Notice></>;
  if (!data) return <>{head}<div className="skel" style={{ height: 420 }} /></>;
  const c = data.customer;
  return (
    <>
      {head}
      <ChartCard fig={data.curve_figure} />
      <DataTable table={data.survival_table} />
      <Caption>&apos;Not reached&apos; means fewer than half of the group churned within the longest observed tenure. Wide shaded bands mean few customers, so be careful reading differences there.</Caption>
      <H3 lg>{data.value_title}</H3>
      <ChartCard fig={data.value_figure} />
      <DataTable table={data.value_table} />
      <Caption>{data.value_caption}</Caption>
      <H3 lg>{c.title}</H3>
      {c.state === "churned" && <Notice>This customer has already churned in the dataset.</Notice>}
      {c.state === "end" && <Notice>This customer&apos;s tenure is at the end of the observed data, so no future months can be estimated.</Notice>}
      {c.state === "ok" && (<>
        <div className="cols" style={{ gridTemplateColumns: "repeat(3, 1fr)" }}>{c.kpis!.map((k) => <Metric key={k.label} {...k} />)}</div>
        <Caption>{c.caption}</Caption>
      </>)}
    </>
  );
}
