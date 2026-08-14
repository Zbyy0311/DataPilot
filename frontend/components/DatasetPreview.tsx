import type { DatasetPreview as DatasetPreviewType } from "@/lib/types";
import DataTable from "./DataTable";

interface DatasetPreviewProps {
  preview: DatasetPreviewType | null;
}

export default function DatasetPreview({ preview }: DatasetPreviewProps) {
  if (!preview) {
    return null;
  }
  return (
    <div>
      <div className="chip-row">
        <span className="chip">{preview.name}</span>
        <span className="chip">{preview.row_count} 行</span>
        <span className="chip">{preview.column_count} 列</span>
      </div>
      <details className="preview-details">
        <summary>
          展开结构与数据预览（{preview.column_count} 列 · 前 {preview.rows.length} 行）
        </summary>
        <div className="stack">
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>列名</th>
                  <th>类型</th>
                  <th>缺失</th>
                  <th>唯一值</th>
                </tr>
              </thead>
              <tbody>
                {preview.columns.map((column) => (
                  <tr key={column.name}>
                    <td>{column.name}</td>
                    <td className="mono">{column.dtype}</td>
                    <td>
                      <span className={`missing-badge ${column.missing > 0 ? "has-missing" : ""}`}>
                        {column.missing}
                      </span>
                    </td>
                    <td>{column.unique ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <DataTable
            columns={preview.columns.map((c) => c.name)}
            rows={preview.rows}
            caption={`数据预览 · 前 ${preview.rows.length} 行`}
          />
        </div>
      </details>
    </div>
  );
}
