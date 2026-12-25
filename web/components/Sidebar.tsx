"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { NAV_GROUPS, hrefOf } from "@/lib/nav";
import { useAuth } from "@/lib/auth";
import { useApp } from "@/lib/state";
import { MultiSelect } from "./MultiSelect";
import { RangeSlider } from "./RangeSlider";

export function Sidebar({ onNavigate }: { onNavigate?: () => void }) {
  const path = usePathname();
  const auth = useAuth();
  const app = useApp();
  const { meta, filters, setFilters } = app;
  const fmt = (n: number) => n.toLocaleString("en-US");
  return (
    <aside className="sidebar" id="sidebar">
      {NAV_GROUPS.map((g) => (
        <div key={g.group}>
          <div className="sb-grp">{g.group}</div>
          {g.pages.map((p) => {
            const active = (hrefOf(p) === "/" ? path === "/" : path === hrefOf(p));
            return <Link key={p} href={hrefOf(p)} className={`nav-btn ${active ? "active" : ""}`}
              aria-current={active ? "page" : undefined} onClick={onNavigate}>{p}</Link>;
          })}
        </div>
      ))}
      {meta && filters && (
        <>
          <hr />
          <div className="sb-head">Filters</div>
          <MultiSelect label="Contract" options={meta.contracts} value={filters.contracts}
            onChange={(contracts) => setFilters({ ...filters, contracts })} />
          <MultiSelect label="Internet service" options={meta.internet} value={filters.internet}
            onChange={(internet) => setFilters({ ...filters, internet })} />
          <RangeSlider label="Tenure (months)" min={0} max={meta.tenure_max} value={filters.tenure}
            onChange={(tenure) => setFilters({ ...filters, tenure })} />
          {(app.count ?? 0) > 0 && <div className="sb-badge"><b>{fmt(app.count ?? 0)}</b> selected · of {fmt(meta.total)}</div>}
          <hr />
          <div className="sb-head">Selected customer</div>
          <div className="field">
            <label htmlFor="cid">Customer ID</label>
            <input id="cid" className="control" placeholder="e.g. 5150-ITWWB" value={app.typed}
              onChange={(e) => app.setTyped(e.target.value)} />
          </div>
          {!app.typed.trim() && app.ids.length > 0 && (
            <div className="field">
              <label htmlFor="pick">...or pick (highest risk first)</label>
              <select id="pick" className="control" value={app.chosen} onChange={(e) => app.setPicked(e.target.value)}>
                {app.ids.map((id) => <option key={id} value={id}>{id}</option>)}
              </select>
            </div>
          )}
          {app.customerMissing && <div className="sb-error">Customer &lsquo;{app.typed.trim()}&rsquo; not found.</div>}
          <div className="sb-status"><span className="sb-dot" /><span className="t">
            Model Ready · <b>{abbr(meta.model_name)}</b> (θ = <b>{meta.threshold.toFixed(2)}</b>)</span></div>
        </>
      )}
      {auth.required && auth.user && (
        <div className="sb-user"><span>Signed in as <b>{auth.user}</b></span>
          <button type="button" onClick={auth.logout}>Sign out</button></div>
      )}
    </aside>
  );
}

function abbr(name: string) {
  const table: Record<string, string> = { "logistic regression": "LR", logistic: "LR", "random forest": "RF",
    "gradient boosting": "GBM", xgboost: "XGB", lightgbm: "LGBM", catboost: "CB" };
  const key = name.trim().toLowerCase();
  return table[key] ?? (key.replace(/-/g, " ").split(/\s+/).filter(Boolean).map((w) => w[0]).join("").slice(0, 4).toUpperCase() || "ML");
}
