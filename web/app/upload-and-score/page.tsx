"use client";
import { useEffect, useState } from "react";
import { Caption, Expander, H3, Kpi, Metric, Notice } from "@/components/Bits";
import { DataTable } from "@/components/DataTable";
import { FileDrop } from "@/components/FileDrop";
import { ChartCard } from "@/components/PlotlyChart";
import { Slider } from "@/components/Slider";
import { Select } from "@/components/Select";
import { ApiError, UploadResult, downloadSample, downloadUploadContacts, downloadUploadScores, getUploadContacts,
  getUploadCustomer, getUploadInfo, uploadScore } from "@/lib/api";
import { useRemote } from "@/lib/useRemote";

type Loaded = { file: File; result?: UploadResult; error?: { kind: "invalid" | "scoring" | "other"; message: string } };
// Like Streamlit's session state: the last upload stays while you move between pages.
let last: Loaded | null = null;

export default function UploadAndScore() {
  const [loaded, setLoaded] = useState<Loaded | null>(last);
  const [busy, setBusy] = useState(false);
  const info = useRemote((s) => getUploadInfo(s), []);

  const onFile = async (file: File) => {
    setBusy(true); last = { file }; setLoaded(last);
    try { last = { file, result: await uploadScore(file) }; }
    catch (e) {
      const status = e instanceof ApiError ? e.status : 0;
      const message = e instanceof ApiError ? e.detail : "Could not reach the API.";
      last = { file, error: { kind: status === 422 || status === 413 ? "invalid" : status === 500 ? "scoring" : "other", message } };
    }
    setLoaded(last); setBusy(false);
  };
  const clear = () => { last = null; setLoaded(null); };

  const maxRows = info.data?.max_rows ?? 10000;
  return (
    <>
      <H3>Score your own customers</H3>
      <Caption>Upload a CSV and get churn probabilities, risk levels, explanations and a report. The model was trained on the IBM Telco dataset, so accuracy on other companies&apos; customers is not guaranteed. The file is processed in memory and not saved by this app. Please do not upload real personal data to a public demo.</Caption>
      <Expander title="Required file format">
        <p className="md-p">A CSV with up to {maxRows.toLocaleString("en-US")} customers and the same columns as the IBM Telco Customer Churn dataset. Required columns:</p>
        <div className="code-block"><pre>{info.data?.required_columns ?? "…"}</pre></div>
        <p className="md-p">Optional: <code>Churn</code> (Yes/No) adds a performance check. <code>gender</code> and <code>TotalCharges</code> are ignored. Values must match the dataset exactly (for example <code>Month-to-month</code>, <code>Fiber optic</code>, <code>Electronic check</code>).</p>
        <div className="cols"><button className="btn auto" onClick={downloadSample}>⬇ Download a sample file</button></div>
      </Expander>
      <FileDrop label="Upload a CSV" file={loaded?.file ?? null} busy={busy} onFile={onFile} onClear={clear} />
      {!loaded && <Notice>Upload a CSV to start. You can try the original <code>data/raw/telco_churn.csv</code>, or the sample file above.</Notice>}
      {busy && <div className="skel" style={{ height: 160 }} />}
      {loaded?.error && (loaded.error.kind === "invalid"
        ? <><Notice kind="error">This file cannot be used:</Notice><div className="code-block wrap"><pre>{loaded.error.message}</pre></div></>
        : <Notice kind="error">{loaded.error.kind === "scoring" ? loaded.error.message : `Upload failed: ${loaded.error.message}`}</Notice>)}
      {loaded?.result && !busy && <Results r={loaded.result} />}
    </>
  );
}

function Results({ r }: { r: UploadResult }) {
  const [customer, setCustomer] = useState(0);
  const [n, setN] = useState(r.contacts.default);
  useEffect(() => { setCustomer(0); setN(r.contacts.default); }, [r.upload_id, r.contacts.default]);
  const cid = r.ids[customer] ?? r.ids[0];
  const detail = useRemote((s) => getUploadCustomer(r.upload_id, cid, s), [r.upload_id, cid]);
  const contacts = useRemote((s) => getUploadContacts(r.upload_id, n, s), [r.upload_id, n], r.contacts.candidates > 0);
  const two = { gridTemplateColumns: "1fr 2fr" };
  return (
    <>
      <Notice kind="success">Scored {r.count.toLocaleString("en-US")} customers.</Notice>
      {r.has_labels && <Caption>Your file has a Churn column, so KPIs and the contact list below cover customers who have NOT churned.</Caption>}
      <div className="cols" style={{ gridTemplateColumns: "repeat(4, 1fr)" }}>{r.kpis.map((k) => <Kpi key={k.label} {...k} />)}</div>
      {r.figures && <div className="cols" style={two}><ChartCard fig={r.figures.donut} /><ChartCard fig={r.figures.treemap} /></div>}
      {r.performance && (<>
        <p className="md-p"><strong>Performance on your labels</strong></p>
        <div className="cols" style={{ gridTemplateColumns: "repeat(3, 1fr)" }}>{r.performance.metrics.map((m) => <Metric key={m.label} {...m} />)}</div>
        <Caption>{r.performance.caption}</Caption>
      </>)}

      <hr className="divider" />
      <H3 lg>Customer detail</H3>
      <Select id="up-customer" label="Customer (highest risk first)" value={customer} options={r.ids} onChange={setCustomer} />
      {detail.failed && <Notice kind="warning">This upload has expired or could not be read. Please upload the file again.</Notice>}
      {detail.data && (<>
        <div className="cols" style={{ gridTemplateColumns: "repeat(3, 1fr)" }}>{detail.data.metrics.map((m) => <Metric key={m.label} {...m} />)}</div>
        <ChartCard fig={detail.data.figure} />
        <p className="md-p"><strong>RECOMMENDATION</strong> <code>{detail.data.rec.source}</code> | priority: <strong>{detail.data.rec.priority}</strong></p>
        <p className="md-p">{detail.data.rec.recommendation}</p>
        <p className="md-p"><strong>Suggested action:</strong> {detail.data.rec.suggested_action}</p>
        <p className="md-p"><strong>Expected objective:</strong> {detail.data.rec.expected_objective}</p>
      </>)}

      <hr className="divider" />
      <H3 lg>Contact list: highest revenue at risk</H3>
      {r.contacts.candidates === 0 ? <Notice>No High or Medium risk customers in this file.</Notice> : (<>
        {r.contacts.max > 1 && <Slider label="Number of customers" min={1} max={r.contacts.max} value={n} onChange={setN} />}
        {contacts.data?.table && <DataTable table={contacts.data.table} />}
        <div className="cols"><button className="btn auto" onClick={() => downloadUploadContacts(r.upload_id, n)}>⬇ Download recommendation report (CSV)</button></div>
      </>)}
      <div className="cols"><button className="btn auto" onClick={() => downloadUploadScores(r.upload_id)}>⬇ Download all scores (CSV)</button></div>
    </>
  );
}
