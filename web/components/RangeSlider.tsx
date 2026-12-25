"use client";
export function RangeSlider({ label, min, max, value, onChange }: {
  label: string; min: number; max: number; value: [number, number]; onChange: (v: [number, number]) => void;
}) {
  const [lo, hi] = value;
  const pct = (v: number) => ((v - min) / Math.max(max - min, 1)) * 100;
  return (
    <div className="field">
      <label>{label}</label>
      <div className="range">
        <div className="track" />
        <div className="fill" style={{ left: `${pct(lo)}%`, width: `${pct(hi) - pct(lo)}%` }} />
        <input type="range" min={min} max={max} value={lo} aria-label={`${label} minimum`}
          onChange={(e) => onChange([Math.min(+e.target.value, hi), hi])} />
        <input type="range" min={min} max={max} value={hi} aria-label={`${label} maximum`}
          onChange={(e) => onChange([lo, Math.max(+e.target.value, lo)])} />
      </div>
      <div className="range-vals"><span>{lo}</span><span>{hi}</span></div>
    </div>
  );
}
