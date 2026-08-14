interface DataTableProps {
  columns: string[];
  rows: Record<string, unknown>[];
  caption?: string;
}

/** Display-friendly number formatting: 2 decimals max, thousands separators. */
export function formatCell(value: unknown): string {
  if (value === null || value === undefined) return "";
  if (typeof value === "number") {
    if (!Number.isFinite(value)) return String(value);
    if (Number.isInteger(value)) return value.toLocaleString("en-US");
    const rounded = Math.round(value * 100) / 100;
    if (rounded === 0 && value !== 0) return value.toPrecision(4);
    return rounded.toLocaleString("en-US", { maximumFractionDigits: 2 });
  }
  return String(value);
}

export default function DataTable({ columns, rows, caption }: DataTableProps) {
  if (rows.length === 0) {
    return <p className="muted">没有可显示的数据行。</p>;
  }
  return (
    <div>
      <div className="table-scroll">
        <table className="data-table">
          <thead>
            <tr>
              {columns.map((column) => (
                <th key={column}>{column}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, index) => (
              <tr key={index}>
                {columns.map((column) => (
                  <td key={column}>{formatCell(row[column])}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {caption && <p className="table-caption">{caption}</p>}
    </div>
  );
}
