"use client";
import { useState } from "react";
import { Caption, Expander, H3, Metric, Notice } from "@/components/Bits";
import { DataTable } from "@/components/DataTable";
import { ChartCard } from "@/components/PlotlyChart";
import { Select } from "@/components/Select";
import { FileDrop } from "@/components/FileDrop";
import { ApiError, getDrift, getExperiments, uploadForDrift } from "@/lib/api";
import { useApp } from "@/lib/state";
import { useRemote } from "@/lib/useRemote";

const SOURCES = ["Customers selected in the sidebar", "Held-out test set", "Upload a CSV"];

function Experiments() {
  const { data, failed } = useRemote((s) => getExperiments(s), []);
  if (failed) return <Notice kind="error">Could not load the experiment history from the API.</Notice>;
  if (!data) return <div className="skel" style={{ height: 160 }} />;
  if (data.empty) return <Notice>No tuning runs are logged yet. Run <code>python -m src.experiment_log --backfill</code> to add the last run, or <code>python -m src.model_tuning</code> to create a new one.</Notice>;
  return (<>
    <DataTable table={data.table} />
    <Caption>One row per tuning run. Records marked backfilled were rebuilt from the saved artifacts, so their code version and package versions are unknown.</Caption>
    <Expander title={data.latest_title}>
      <DataTable table={data.models} />
      <p className="md-p">{data.latest_text}</p>
      {data.params.map((p) => (<div key={p.name}><p className="md-p"><strong>{p.name}</strong> best settings</p>
        <pre className="json-block">{JSON.stringify(p.json, null, 2)}</pre></div>))}
    </Expander>
    {data.trend && <ChartCard fig={data.trend} />}
  </>);
}

function DriftCheck({ source, uploadId }: { source: "sidebar" | "test" | "upload"; uploadId?: string }) {
  const { filters } = useApp();
  const [feature, setFeature] = useState<string | null>(null);
  const { data, failed } = useRemote((s) => getDrift(source, filters!, feature, s, uploadId), [source, JSON.stringify(filters), feature, uploadId], !!filters);
  if (failed) return <Notice kind="error">Could not run the drift check on the API. If you uploaded a file a while ago, upload it again.</Notice>;
  if (!data) return <div className="skel" style={{ height: 300 }} />;
  if (data.empty) return <Notice>No customers match the current filters.</Notice>;
  return (<>
    {data.warning && <Notice kind="warning">{data.warning}</Notice>}
    {source === "sidebar" && <Caption>A filtered group differs from the training data by construction, so this shows how the check reacts. Clear the sidebar filters to see an unchanged picture.</Caption>}
    <div className="cols" style={{ gridTemplateColumns: "repeat(4, 1fr)" }}>{data.kpis.map((k) => <Metric key={k.label} {...k} />)}</div>
    <ChartCard fig={data.psi_figure} />
    <DataTable table={data.table} />
    <Select id="drift-feature" label="Look at one feature" value={data.features.indexOf(data.feature)} options={data.features}
      onChange={(i) => setFeature(data.features[i])} />
    <ChartCard fig={data.feature_figure} />
    {data.prediction && (<>
      <H3 lg>Has the model&apos;s output shifted?</H3>
      <div className="cols" style={{ gridTemplateColumns: "repeat(3, 1fr)" }}>{data.prediction.metrics.map((m) => <Metric key={m.label} {...m} />)}</div>
      <Caption>{data.prediction.caption}</Caption>
    </>)}
  </>);
}

let lastDriftUpload: { file: File; id?: string; error?: string } | null = null;

function UploadDrift() {
  const [up, setUp] = useState(lastDriftUpload);
  const [busy, setBusy] = useState(false);
  const onFile = async (file: File) => {
    setBusy(true); lastDriftUpload = { file }; setUp(lastDriftUpload);
    try { lastDriftUpload = { file, id: (await uploadForDrift(file)).upload_id }; }
    catch (e) { lastDriftUpload = { file, error: e instanceof ApiError ? e.detail : "Could not reach the API." }; }
    setUp(lastDriftUpload); setBusy(false);
  };
  return (<>
    <FileDrop label="Upload a CSV in the Telco format (see the Upload & Score tab)" file={up?.file ?? null} busy={busy}
      onFile={onFile} onClear={() => { lastDriftUpload = null; setUp(null); }} />
    {!up && <Notice>Upload a CSV to compare it with the training data.</Notice>}
    {up?.error && <><Notice kind="error">This file cannot be used:</Notice><div className="code-block wrap"><pre>{up.error}</pre></div></>}
    {up?.id && !busy && <DriftCheck source="upload" uploadId={up.id} />}
  </>);
}

export default function Monitoring() {
  const [source, setSource] = useState(0);
  return (
    <>
      <H3>Monitoring</H3>
      <Caption>Keep track of how the model was built over time, and check whether the data it is used on still looks like the data it learned from.</Caption>
      <H3 lg>Experiment history</H3>
      <Experiments />
      <hr className="divider" />
      <H3 lg>Data drift check</H3>
      <Caption>Does new data look like the data the model was trained on? PSI (population stability index) compares each feature&apos;s distribution. A drift flag means the model is being used on customers unlike its training data. It does not mean the model is wrong; check its performance once outcomes are known.</Caption>
      <div className="mfield"><label>Compare the training data with</label>
        <div className="radio-row" role="radiogroup">{SOURCES.map((t, i) => (
          <label key={t} className="radio"><input type="radio" name="drift-src" checked={source === i} onChange={() => setSource(i)} /><span>{t}</span></label>))}</div></div>
      {source === 2 ? <UploadDrift /> : <DriftCheck source={source === 0 ? "sidebar" : "test"} />}
    </>
  );
}
