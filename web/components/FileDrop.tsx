"use client";
import { useRef, useState } from "react";

const size = (bytes: number) => (bytes < 1024 * 1024 ? `${(bytes / 1024).toFixed(1)}KB` : `${(bytes / (1024 * 1024)).toFixed(1)}MB`);

/** A file picker that looks like Streamlit's st.file_uploader. */
export function FileDrop({ label, file, busy, onFile, onClear, limit = "8MB" }: {
  label: string; file: File | null; busy?: boolean; onFile: (f: File) => void; onClear: () => void; limit?: string;
}) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const take = (f: File | undefined) => { if (f) onFile(f); };
  return (
    <div className="mfield">
      <label>{label}</label>
      <div className={`drop${over ? " over" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); take(e.dataTransfer.files[0]); }}>
        <svg viewBox="0 0 24 24" width="32" height="32" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
          <path d="M7 18a4 4 0 0 1-.6-7.96A5.5 5.5 0 0 1 17 8.5a4.5 4.5 0 0 1 .5 9" /><polyline points="9 13 12 10 15 13" /><line x1="12" y1="10" x2="12" y2="20" />
        </svg>
        <div className="txt"><div>Drag and drop file here</div><small>Limit {limit} per file • CSV</small></div>
        <button type="button" className="browse" onClick={() => input.current?.click()}>Browse files</button>
        <input ref={input} type="file" accept=".csv,text/csv" hidden aria-label={label}
          onChange={(e) => { take(e.target.files?.[0]); e.target.value = ""; }} />
      </div>
      {file && (
        <div className="picked"><span className="fi">📄</span><span className="nm">{file.name}</span><small>{size(file.size)}</small>
          {busy ? <small>uploading…</small> : <button type="button" aria-label="Remove file" onClick={onClear}>×</button>}</div>
      )}
    </div>
  );
}
