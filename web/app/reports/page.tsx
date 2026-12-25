"use client";
import { useState } from "react";
import { Caption, H3, Notice } from "@/components/Bits";
import { DataTable } from "@/components/DataTable";
import { MultiSelect } from "@/components/MultiSelect";
import { Slider } from "@/components/Slider";
import { Filters, Report, downloadBase64, prepareReport } from "@/lib/api";
import { useApp } from "@/lib/state";

const XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";
// Like Streamlit's session_state: a prepared report stays until the page is reloaded.
let prepared: { signature: string; report: Report } | null = null;

export default function Reports() {
  const { filters, meta, count } = useApp();
  const [levels, setLevels] = useState(["High", "Medium"]);
  const [topN, setTopN] = useState(50);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(false);
  const [, rerender] = useState(0);

  const f = filters as Filters;
  const filterText = `${(count ?? 0).toLocaleString("en-US")} of ${meta!.total.toLocaleString("en-US")} customers | contract: ${f.contracts.join(", ")} | internet service: ${f.internet.join(", ")} | tenure ${f.tenure[0]} to ${f.tenure[1]} months`;
  const signature = JSON.stringify([filterText, levels, topN]);

  const prepare = async () => {
    setBusy(true); setError(false);
    try { prepared = { signature, report: await prepareReport({ filters: f, levels, top_n: topN }) }; rerender((n) => n + 1); }
    catch { setError(true); } finally { setBusy(false); }
  };
  const stamp = new Date().toISOString().slice(0, 10).replace(/-/g, "");
  const r = prepared?.report;
  return (
    <>
      <H3>Download a report</H3>
      <Caption>A PDF report and an Excel workbook for the customers selected in the sidebar: key numbers, findings, model performance on held-out customers, the contact list with rule-based suggested actions, and the assumptions and limitations. Everything in it comes from the data and the saved model, and the report says what it cannot show. Scores for customers the model trained on are slightly optimistic.</Caption>
      <div className="cols" style={{ gridTemplateColumns: "2fr 1fr" }}>
        <MultiSelect className="mfield" label="Risk levels in the contact list" options={["High", "Medium"]} value={levels} onChange={setLevels} />
        <Slider label="Customers in the contact list" min={10} max={200} step={10} value={topN} onChange={setTopN} />
      </div>
      <Caption>Customers in this report: {filterText}</Caption>
      <div className="cols"><button className="btn auto" disabled={busy} onClick={prepare}>{busy ? "Building the report..." : "Prepare report"}</button></div>
      {error && <Notice kind="error">The report could not be built. Check the API logs.</Notice>}
      {!r && !busy && <Notice>Choose the settings, then click Prepare report.</Notice>}
      {r && prepared!.signature !== signature && (
        <Notice kind="warning">The filters or settings changed since this report was prepared. Click Prepare report again to update it.</Notice>
      )}
      {r && (<>
        <div className="cols" style={{ gridTemplateColumns: "1fr 1fr" }}>
          <button className="btn auto" onClick={() => downloadBase64(r.pdf_b64, "application/pdf", `churn_report_${stamp}.pdf`)}>⬇ Download PDF report</button>
          <button className="btn auto" onClick={() => downloadBase64(r.xlsx_b64, XLSX, `churn_report_${stamp}.xlsx`)}>⬇ Download Excel workbook</button>
        </div>
        <H3 lg>What is in the report</H3>
        <DataTable table={r.kpis} />
        <ul className="md-ul" style={{ marginTop: 0 }}>{r.findings.map((t) => <li key={t}>{t}</li>)}</ul>
        {r.contact ? (<>
          <p className="md-p"><strong>Contact list preview</strong> ({r.contact.count.toLocaleString("en-US")} customers in the files)</p>
          <DataTable table={r.contact.table} />
        </>) : <Notice>No customers match the chosen risk levels, so the contact list is empty.</Notice>}
      </>)}
    </>
  );
}
