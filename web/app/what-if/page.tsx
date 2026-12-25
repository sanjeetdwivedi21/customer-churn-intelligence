"use client";
import { useEffect, useState } from "react";
import { CStrip, Caption, Notice, Section, TabHead, money } from "@/components/Bits";
import { Select } from "@/components/Select";
import { getWhatIfLevers, simulateWhatIf } from "@/lib/api";
import { useApp } from "@/lib/state";
import { useRemote } from "@/lib/useRemote";

export default function WhatIf() {
  const { chosen } = useApp();
  const { data, failed } = useRemote((s) => getWhatIfLevers(chosen, s), [chosen], !!chosen);
  const [picked, setPicked] = useState<Record<string, string | number>>({});

  // Start from the customer's current values whenever the customer changes.
  useEffect(() => {
    if (data) setPicked(Object.fromEntries(data.levers.map((l) => [l.feature, l.current])));
  }, [data]);
  const ready = !!data && data.levers.every((l) => l.feature in picked);
  const sim = useRemote((s) => simulateWhatIf(chosen, picked, s), [chosen, JSON.stringify(picked)], ready);

  const head = (
    <TabHead title="What-if Simulator">
      Test contract, add-on, and billing changes to simulate how churn probability and protected annual revenue respond.
    </TabHead>
  );
  if (failed) return <>{head}<Notice kind="error">Could not load this customer from the API.</Notice></>;
  if (!data) return <>{head}<div className="skel" style={{ height: 300 }} /></>;

  const select = (feature: string) => {
    const lever = data.levers.find((l) => l.feature === feature)!;
    const index = Math.max(0, lever.options.findIndex((o) => o.value === picked[feature]));
    return <Select id={`wf-${feature}`} label={lever.label} value={index} options={lever.options.map((o) => o.label)}
      onChange={(i) => setPicked({ ...picked, [feature]: lever.options[i].value })} />;
  };
  const r = sim.data;
  const pct = (p: number) => `${(p * 100).toFixed(1)}%`;
  const color = r && r.is_drop ? "#0D9488" : "#DC2626";
  return (
    <>
      {head}
      <CStrip s={data.strip} />
      <Section title="Simulation levers" subtitle="Adjust contract, add-ons and billing to see the estimated risk shift" />
      <div className="cols" style={{ gridTemplateColumns: "1fr 1fr" }}>{select("contract")}{select("payment_method")}</div>
      <div className="cols" style={{ gridTemplateColumns: "1fr 1fr 1fr" }}>
        {select("tech_support")}{select("online_security")}{select("paperless_billing")}
      </div>
      {r ? (
        <div className="wf-card">
          <div className="wf-head">Simulation impact · Before vs. After{" "}
            <span style={{ fontSize: ".7rem", color: "#9CA3AF", fontWeight: 500 }}>(SHAP-based estimate)</span></div>
          <div className="wf-row">
            <div className="wf-grp"><span className="wf-lbl">Baseline risk</span><span className="wf-big">{pct(r.baseline)}</span></div>
            <span className="wf-arrow">→</span>
            <div className="wf-grp"><span className="wf-lbl">Simulated risk</span><span className="wf-big" style={{ color }}>{pct(r.simulated)}</span></div>
            <span className={`wf-delta ${r.is_drop ? "down" : "up"}`}>
              {r.is_drop ? "▼" : "▲"} {r.delta_pct >= 0 ? "+" : ""}{r.delta_pct.toFixed(1)}% risk</span>
            <div className="wf-grp"><span className="wf-lbl">Annual revenue protected</span><span className="wf-big">{money(r.annual_protected, 0)}</span></div>
          </div>
          <div className="wf-bars">
            <div className="wf-bar-row"><span className="wf-bar-lbl">Baseline</span>
              <div className="wf-bar-bg"><div className="wf-bar-fill" style={{ width: pct(r.baseline), background: "#DC2626" }} /></div>
              <span className="wf-bar-val">{pct(r.baseline)}</span></div>
            <div className="wf-bar-row"><span className="wf-bar-lbl">Simulated</span>
              <div className="wf-bar-bg"><div className="wf-bar-fill" style={{ width: pct(r.simulated), background: color }} /></div>
              <span className="wf-bar-val">{pct(r.simulated)}</span></div>
          </div>
        </div>
      ) : <div className="skel" style={{ height: 140 }} />}
      {r && !r.is_drop && (
        <Caption>These levers do not lower this customer&apos;s estimated risk — try a longer contract or adding tech support / online security for a bigger drop.</Caption>
      )}
    </>
  );
}
