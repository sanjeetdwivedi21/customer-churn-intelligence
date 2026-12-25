"use client";
import { useEffect, useState } from "react";
import { CStrip, Caption, Notice, Section, TabHead } from "@/components/Bits";
import { DataTable } from "@/components/DataTable";
import { Slider } from "@/components/Slider";
import { Advisor, downloadContacts, downloadText, generateAdvisorLlm, getAdvisor, getContacts } from "@/lib/api";
import { useApp } from "@/lib/state";
import { useRemote } from "@/lib/useRemote";

// Like Streamlit's session_state: an LLM plan is kept per customer until the page is reloaded.
const llmPlans: Record<string, Advisor> = {};

export default function AIRetentionAdvisor() {
  const { chosen, filters } = useApp();
  const base = useRemote((s) => getAdvisor(chosen, s), [chosen], !!chosen);
  const [llm, setLlm] = useState<Advisor | null>(null);
  const [busy, setBusy] = useState(false);
  const [channel, setChannel] = useState<"Email" | "Call script">("Email");
  const [n, setN] = useState(20);
  const contacts = useRemote((s) => getContacts(filters!, n, s), [JSON.stringify(filters), n], !!filters);

  useEffect(() => { setLlm(llmPlans[chosen] ?? null); }, [chosen]);

  const generate = async () => {
    setBusy(true);
    try {
      const plan = await generateAdvisorLlm(chosen);
      llmPlans[chosen] = plan; setLlm(plan);
    } catch {
      const failed = { ...(base.data as Advisor), notice: "NVIDIA NIM request failed — showing the rule-based plan." };
      llmPlans[chosen] = failed; setLlm(failed);
    } finally { setBusy(false); }
  };

  const head = (
    <TabHead title="AI Retention Advisor">
      Tailored retention diagnosis, recommended intervention offer, and ready-to-send outreach guidance for the selected customer.
    </TabHead>
  );
  if (base.failed) return <>{head}<Notice kind="error">Could not load this customer from the API.</Notice></>;
  if (!base.data) return <>{head}<div className="skel" style={{ height: 300 }} /></>;

  const view = llm ?? base.data;                       // LLM result (or its fallback notice) wins once requested
  const script = view.scripts[channel === "Email" ? "email" : "call"];
  return (
    <>
      {head}
      <CStrip s={base.data.strip} />
      <Section title="Recommendation" subtitle={`Personalised retention plan for ${chosen}`} />
      <div className="cols"><button className="btn gen" disabled={busy} onClick={generate}>
        {busy ? "Generating personalised retention plan..." : "Generate with LLM (NVIDIA NIM)"}</button></div>
      <div className="powered">Powered by NVIDIA NIM • Real-time generative advisory</div>
      {view.notice && <div className="note-box">ℹ️ {view.notice}</div>}
      <div className="adv-grid">
        <div className="adv-block"><div className="h">Primary churn drivers</div>
          <ul className="adv-drivers">{view.drivers.map((d) => (
            <li key={d.description}><span>{d.description}</span><span className="w">+{d.impact.toFixed(2)}</span></li>))}</ul></div>
        <div className="adv-block adv-offer">
          <div className="h">Recommended retention offer <span className="pill-chip">{view.badge}</span> · priority {view.rec.priority}</div>
          <div className="t">{view.rec.suggested_action}</div>
          <div className="d">{view.rec.recommendation}</div>
          <div className="e">Expected: {view.rec.expected_objective}</div></div>
      </div>

      <div className="mfield">
        <label>Outreach channel</label>
        <div className="radio-row" role="radiogroup">
          {(["Email", "Call script"] as const).map((c) => (
            <label key={c} className="radio"><input type="radio" name="chan" checked={channel === c} onChange={() => setChannel(c)} /><span>{c}</span></label>
          ))}
        </div>
      </div>
      <Section title="Ready-to-send outreach script" subtitle={`${channel.toLowerCase()} · customer ${chosen}`} />
      <div className="code-block"><pre>{script}</pre></div>
      <div className="cols"><button className="btn auto" onClick={() => downloadText(script, `outreach_${chosen}.txt`)}>⬇ Download script</button></div>

      <hr className="divider" />
      <Section title="Contact list" subtitle="Highest revenue at risk — call these first" />
      <Slider label="Number of customers" min={5} max={100} value={n} onChange={setN} />
      {contacts.failed && <Notice kind="error">Could not load the contact list from the API.</Notice>}
      {contacts.data && (contacts.data.table ? (
        <>
          <DataTable table={contacts.data.table} />
          <div className="cols"><button className="btn auto" onClick={() => downloadContacts(filters!, n)}>⬇ Download recommendation report (CSV)</button></div>
        </>
      ) : <Notice>No High or Medium risk active customers in the current filter.</Notice>)}
      <Caption>The rule-based plan only suggests actions linked to a driver the model flagged where the customer&apos;s real data matches. Drivers show association with the model&apos;s prediction, not cause.</Caption>
    </>
  );
}
