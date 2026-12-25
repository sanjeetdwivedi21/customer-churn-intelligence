export type Table = { columns: { name: string; align: "left" | "right" }[]; rows: string[][] };

/** Looks like st.dataframe in this app: grey header, cream rows, 1px grid, rounded frame. */
export function DataTable({ table }: { table: Table }) {
  return (
    <div className="dtable"><div className="dtable-scroll">
      <table>
        <thead><tr>{table.columns.map((c) => <th key={c.name} className={c.align}>{c.name}</th>)}</tr></thead>
        <tbody>{table.rows.map((r, i) => (
          <tr key={i}>{r.map((v, j) => <td key={j} className={table.columns[j].align}>{v}</td>)}</tr>
        ))}</tbody>
      </table>
    </div></div>
  );
}
