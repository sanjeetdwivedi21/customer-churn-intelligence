"use client";
import { useEffect, useRef, useState } from "react";

export function MultiSelect({ label, options, value, onChange, className = "field" }: {
  label: string; options: string[]; value: string[]; onChange: (v: string[]) => void; className?: string;
}) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const close = (e: MouseEvent) => ref.current && !ref.current.contains(e.target as Node) && setOpen(false);
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, []);
  const toggle = (o: string) => onChange(value.includes(o) ? value.filter((v) => v !== o) : options.filter((x) => x === o || value.includes(x)));
  return (
    <div className={className} ref={ref}>
      <label>{label}</label>
      <div className={`ms ${open ? "open" : ""}`}>
        <div className="control" onClick={() => setOpen(!open)}>
          {value.length === 0 && <span className="ms-empty">Choose options</span>}
          {value.map((v) => (
            <span className="tag" key={v}>{v}
              <button aria-label={`Remove ${v}`} onClick={(e) => { e.stopPropagation(); toggle(v); }}>×</button>
            </span>
          ))}
          <svg className="chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><polyline points="6 9 12 15 18 9" /></svg>
        </div>
        {open && (
          <div className="ms-menu">
            {options.map((o) => <div key={o} className={value.includes(o) ? "sel" : ""} onClick={() => toggle(o)}>{o}</div>)}
          </div>
        )}
      </div>
    </div>
  );
}
