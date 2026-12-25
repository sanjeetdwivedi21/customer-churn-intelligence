"use client";
export function Slider({ label, min, max, step = 1, value, onChange, format }: {
  label: string; min: number; max: number; step?: number; value: number; onChange: (v: number) => void;
  format?: (v: number) => string;
}) {
  const f = format ?? String;
  const pct = ((value - min) / (max - min)) * 100;
  return (
    <div className="slider">
      <label>{label}</label>
      <div className="wrap" style={{ ["--pct" as string]: `${pct}%` }}>
        <span className="val" style={{ left: `${pct}%` }}>{f(value)}</span>
        <input type="range" min={min} max={max} step={step} value={value} aria-label={label}
          onChange={(e) => onChange(+e.target.value)} />
      </div>
      <div className="ends"><span>{f(min)}</span><span>{f(max)}</span></div>
    </div>
  );
}
