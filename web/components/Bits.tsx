export function Kpi({ label, value, sub, color, insight }: { label: string; value: string; sub: string; color: string; insight?: string }) {
  return (
    <div className="kpi">
      <div className="l">{label}</div>
      <div className="v">{value}</div>
      <div className="s">{sub}{insight && <> · <span className="ctx" style={{ color }}>{insight}</span></>}</div>
    </div>
  );
}
export const Section = ({ title, subtitle = "" }: { title: string; subtitle?: string }) => (
  <div className="sec"><div className="sec-hd"><h3>{title}</h3><span>{subtitle}</span></div></div>
);
export const TabHead = ({ title, children }: { title: string; children: React.ReactNode }) => (
  <div className="tab-head"><div className="t">{title}</div><div className="d">{children}</div></div>
);
export const Caption = ({ children }: { children: React.ReactNode }) => <p className="caption">{children}</p>;

import type { Strip } from "@/lib/api";

const RISK_COLOR = { High: "#DC2626", Medium: "#D97706", Low: "#0D9488" } as const;
export const money = (n: number, d = 2) => "$" + n.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });

/** The one-line customer context shown at the top of every customer page. */
export function CStrip({ s }: { s: Strip }) {
  return (
    <div className="cstrip">
      <div className="grp"><span className="lbl">Customer</span><span className="val mono">{s.customer_id}</span></div><span className="sep" />
      <div className="grp"><span className="lbl">Risk</span><span className="badge" style={{ background: RISK_COLOR[s.risk_level] }}>{s.risk_level}</span></div><span className="sep" />
      <div className="grp"><span className="lbl">Tenure</span><span className="val mono">{s.tenure_months} mo</span></div><span className="sep" />
      <div className="grp"><span className="lbl">Monthly charge</span><span className="val mono">{money(s.monthly_charges)}</span></div><span className="sep" />
      <div className="grp"><span className="lbl">Status</span>
        <span className="val" style={{ color: s.churned ? "#DC2626" : "#0D9488" }}>{s.churned ? "Churned" : "Active"}</span></div>
    </div>
  );
}

export const Notice = ({ kind = "info", children }: { kind?: "info" | "warning" | "error" | "success"; children: React.ReactNode }) =>
  <div className={`alert ${kind === "info" ? "" : kind}`}>{children}</div>;

export const Metric = ({ label, value, help, delta }: { label: string; value: string; help?: string; delta?: { text: string; positive: boolean } }) => (
  <div className="metric"><div className="l">{label}{help && <i title={help}>?</i>}</div><div className="v">{value}</div>
    {delta && <div className={`d ${delta.positive ? "up" : "down"}`}>{delta.positive ? "▲" : "▼"} {delta.text}</div>}</div>
);

/** **bold** markers (as in the Streamlit markdown strings) become <strong>. */
export const RichText = ({ text }: { text: string }) => (
  <>{text.split("**").map((part, i) => (i % 2 ? <strong key={i}>{part}</strong> : <span key={i}>{part}</span>))}</>
);

export const RoiKpi = ({ label, value, unit, accent }: { label: string; value: string; unit: string; accent?: boolean }) => (
  <div className="roi-kpi"><div className="l">{label}</div><div className={`v${accent ? " roi" : ""}`}>{value}<span className="u">{unit}</span></div></div>
);

const Arrow = ({ up }: { up: boolean }) => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    {up ? <><line x1="12" y1="19" x2="12" y2="5" /><polyline points="5 12 12 5 19 12" /></>
        : <><line x1="12" y1="5" x2="12" y2="19" /><polyline points="19 12 12 19 5 12" /></>}
  </svg>
);
export const Driver = ({ up, children }: { up: boolean; children: React.ReactNode }) => (
  <div className="driver" style={{ ["--dc" as string]: up ? "#DC2626" : "#0D9488" }}><span className="m"><Arrow up={up} /></span><span>{children}</span></div>
);

export function Expander({ title, children, onOpen }: { title: string; children: React.ReactNode; onOpen?: () => void }) {
  return (
    <details className="exp" onToggle={(e) => (e.currentTarget as HTMLDetailsElement).open && onOpen?.()}>
      <summary>{title}</summary><div className="exp-body">{children}</div>
    </details>
  );
}
export const H3 = ({ children, lg }: { children: React.ReactNode; lg?: boolean }) => <h3 className={`md-h3${lg ? " lg" : ""}`}>{children}</h3>;
