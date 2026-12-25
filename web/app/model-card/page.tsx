"use client";
import { Caption, Expander, H3, Metric, Notice } from "@/components/Bits";
import { DataTable } from "@/components/DataTable";
import { getModelCard } from "@/lib/api";
import { useRemote } from "@/lib/useRemote";

const Bullets = ({ title, items }: { title: string; items: string[] }) => (
  <div><p className="md-p"><strong>{title}</strong></p><ul className="md-ul">{items.map((t) => <li key={t}>{t}</li>)}</ul></div>
);

export default function ModelCard() {
  const { data: m, failed } = useRemote((s) => getModelCard(s), []);
  const head = <><H3>Model card</H3><Caption>A plain-language summary of what this model is, how it was built, how well it works and where it should not be trusted.</Caption></>;
  if (failed) return <>{head}<Notice kind="error">Could not load the model card from the API.</Notice></>;
  if (!m) return <>{head}<div className="skel" style={{ height: 380 }} /></>;
  return (
    <>
      {head}
      <H3 lg>Overview</H3>
      <div className="cols" style={{ gridTemplateColumns: "repeat(4, 1fr)", gap: "2rem" }}>
        <div><div className="soft-lbl">Model</div><div style={{ fontSize: "1.4rem", fontWeight: 600 }}>{m.model_name}</div></div>
        <div><div className="soft-lbl">Trained on</div>
          <div style={{ display: "flex", alignItems: "baseline", gap: 6, whiteSpace: "nowrap" }}>
            <span className="big-num">{m.trained_rows}</span><span style={{ fontSize: ".9rem", color: "#52525b" }}>customers</span></div></div>
        <Metric label="Decision threshold" value={m.threshold} />
        <Metric label="Features" value={String(m.features)} />
      </div>
      <Caption>{m.trained_caption}</Caption>

      <H3 lg>Intended use</H3>
      <div className="cols" style={{ gridTemplateColumns: "1fr 1fr" }}>
        <Bullets title="Intended" items={["Rank telecom customers by churn risk to decide who to contact first", "Estimate monthly revenue at risk", "Explain which factors the model associates with higher risk", "Support a human decision about retention offers"]} />
        <Bullets title="Not intended" items={["Automated decisions about a customer without human review", "Claims about what causes churn", "Scoring customers of other industries or very different markets", "Decisions about credit, eligibility or pricing for individuals"]} />
      </div>

      <H3 lg>Training data</H3>
      <p className="md-p">{m.training_data}</p>
      <Expander title="Features used by the model">
        <p className="md-p">{m.feature_columns}</p>
        <Caption>Not used: customer ID, gender, monthly charges and total charges. Monthly charges only feed the revenue-at-risk estimate.</Caption>
      </Expander>

      <H3 lg>Performance on held-out customers</H3>
      <div className="cols" style={{ gridTemplateColumns: "repeat(6, 1fr)" }}>{m.performance.map((p) => <Metric key={p.label} {...p} />)}</div>
      <Caption>{m.performance_caption}</Caption>
      {m.comparison && (<>
        <p className="md-p"><strong>Models compared</strong> (training data, out-of-fold)</p>
        <DataTable table={m.comparison} />
        <Caption>The simplest model whose net benefit was within 2% of the best was chosen.</Caption>
      </>)}

      <H3 lg>Business assumptions (not from the dataset)</H3>
      <p className="md-p">{m.assumptions}</p>

      <H3 lg>What drives the predictions</H3>
      {m.drivers && <DataTable table={m.drivers} />}
      <Caption>SHAP values describe what the model does, not what causes churn.</Caption>

      <H3 lg>Limitations and responsible use</H3>
      <ul className="md-ul" style={{ marginTop: 0 }}>
        <li>The data shows associations, not causes. A real change may not have the same effect as the model predicts.</li>
        <li>It is a snapshot of one telecom dataset. Accuracy on other companies&apos; customers is not guaranteed.</li>
        <li>Scores on the dashboard are in-sample for the customers the model trained on, so they are slightly optimistic. The numbers above use customers it never saw.</li>
        <li>Senior citizen status is a model input; gender is not. Performance for different customer groups is in the Subgroups tab. Groups are small, so differences are often within noise, and that tab is a descriptive check, not a fairness certification.</li>
        <li>Offer cost, success rate and value horizon are assumptions. Test a campaign on a sample with a control group before relying on the estimated benefit.</li>
        <li>A person should review recommendations before any customer is contacted.</li>
      </ul>
    </>
  );
}
