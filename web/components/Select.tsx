"use client";
export function Select({ label, value, options, onChange, id }: {
  label: string; value: number; options: string[]; onChange: (index: number) => void; id: string;
}) {
  return (
    <div className="mfield">
      <label htmlFor={id}>{label}</label>
      <select id={id} className="control light" value={value} onChange={(e) => onChange(+e.target.value)}>
        {options.map((o, i) => <option key={i} value={i}>{o}</option>)}
      </select>
    </div>
  );
}
