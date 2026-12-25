"use client";
import { CStrip, Caption, Notice, Section, TabHead } from "@/components/Bits";
import { ChartCard } from "@/components/PlotlyChart";
import { getExplain } from "@/lib/api";
import { useApp } from "@/lib/state";
import { useRemote } from "@/lib/useRemote";

export default function ExplainableAI() {
  const { chosen } = useApp();
  const { data, failed } = useRemote((s) => getExplain(chosen, s), [chosen], !!chosen);
  const head = (
    <TabHead title="Explainable AI">
      Compare model-wide feature importance against local SHAP drivers pushing this customer&apos;s churn risk up or down.
    </TabHead>
  );
  if (failed) return <>{head}<Notice kind="error">Could not load this customer from the API.</Notice></>;
  if (!data) return <>{head}<div className="skel" style={{ height: 430 }} /></>;
  return (
    <>
      {head}
      <CStrip s={data.strip} />
      <Section title="Global vs local drivers" subtitle="Model-wide importance versus this customer" />
      <div className="cols" style={{ gridTemplateColumns: "1fr 1fr" }}>
        <ChartCard fig={data.figures.global} /><ChartCard fig={data.figures.waterfall} />
      </div>
      <Caption>SHAP values are in log-odds and describe what the MODEL does, not what causes churn. Right chart: customer {chosen}.</Caption>
    </>
  );
}
