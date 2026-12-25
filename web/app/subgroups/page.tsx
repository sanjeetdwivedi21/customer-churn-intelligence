"use client";
import { useState } from "react";
import { Caption } from "@/components/Bits";
import { DataTable } from "@/components/DataTable";
import { ChartCard } from "@/components/PlotlyChart";
import { getSubgroups } from "@/lib/api";
import { useRemote } from "@/lib/useRemote";

export default function Subgroups() {
  const [pool, setPool] = useState<"test" | "all">("test");
  const [grouping, setGrouping] = useState<string | null>(null);
  const { data, failed } = useRemote((signal) => getSubgroups(pool, grouping, signal), [pool, grouping]);

  if (failed) return <div className="alert error">Could not load the subgroup check from the API.</div>;
  if (!data) return <div className="skel" style={{ height: 420 }} />;
  const pct = data.threshold.toFixed(2);
  return (
    <>
      <h3 className="md-h3">Subgroup check</h3>
      <Caption>Does the model work equally well for different groups of customers? This is a descriptive check, not a certification of fairness. Groups are small, so every recall comes with a 95% interval, and groups with fewer than 50 customers or 20 churners are marked as small and left out of the gap summary.</Caption>

      <div className="mfield">
        <label>Customers to evaluate</label>
        <div className="radio-row" role="radiogroup">
          {(["test", "all"] as const).map((k) => (
            <label key={k} className="radio"><input type="radio" name="pool" checked={pool === k} onChange={() => setPool(k)} />
              <span>{data.pools[k]}</span></label>
          ))}
        </div>
      </div>

      <h3 className="md-h3 lg">Largest gaps between groups</h3>
      <DataTable table={data.summary} />
      <Caption>Recall = share of real churners the model flags at the decision threshold ({pct}). Calibration gap = average predicted churn rate minus actual churn rate. If the intervals overlap, the difference between the best and worst group may just be noise. Large recall gaps for contract, internet service, tenure and payment are expected: those groups have very different churn rates, and the model gives low-churn groups lower probabilities, so fewer of their rare churners cross the threshold. The calibration gap is the more useful column: it shows whether the probabilities themselves are right for each group.</Caption>

      <div className="mfield">
        <label htmlFor="grp">Look at one grouping</label>
        <select id="grp" className="control light" value={data.grouping} onChange={(e) => setGrouping(e.target.value)}>
          {data.groupings.map((g) => <option key={g}>{g}</option>)}
        </select>
      </div>
      <div className="cols" style={{ gridTemplateColumns: "1fr 1fr" }}>
        <ChartCard fig={data.figures.recall} /><ChartCard fig={data.figures.calibration} />
      </div>
      <DataTable table={data.table} />
      <Caption>Gender is not a model input and is shown only to check for differences. Senior citizen status is a model input. A gap in recall does not by itself show unfair treatment, and equal recall is only one of several possible fairness criteria. If the interval for a group is wide, there is not enough data to say.</Caption>
    </>
  );
}
