import type { ReactNode } from "react";

/** Render **bold** and `code` inline segments. */
function renderInline(text: string, keyPrefix: string): ReactNode[] {
  const nodes: ReactNode[] = [];
  let rest = text;
  let key = 0;
  const pattern = /(\*\*[^*]+\*\*|`[^`]+`)/;
  while (rest.length > 0) {
    const match = rest.match(pattern);
    if (!match || match.index === undefined) {
      nodes.push(<span key={`${keyPrefix}-s${key++}`}>{rest}</span>);
      break;
    }
    if (match.index > 0) {
      nodes.push(<span key={`${keyPrefix}-s${key++}`}>{rest.slice(0, match.index)}</span>);
    }
    const token = match[0];
    if (token.startsWith("**")) {
      nodes.push(<strong key={`${keyPrefix}-b${key++}`}>{token.slice(2, -2)}</strong>);
    } else {
      nodes.push(
        <code key={`${keyPrefix}-c${key++}`} className="report-code">
          {token.slice(1, -1)}
        </code>
      );
    }
    rest = rest.slice(match.index + token.length);
  }
  return nodes;
}

function splitRow(line: string): string[] {
  return line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|");
}

const TABLE_SEPARATOR = /^\s*\|?[\s:|-]+\|[\s:|-]*$/;

/**
 * Dependency-free renderer for the markdown-lite subset the LLM reports use:
 * headings, bold, inline code, lists, pipe tables, paragraphs.
 */
export default function Markdown({ text }: { text: string }) {
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  const blocks: ReactNode[] = [];
  let i = 0;
  let blockKey = 0;

  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) {
      i++;
      continue;
    }

    const heading = line.match(/^(#{1,4})\s+(.*)$/);
    if (heading) {
      const level = heading[1].length;
      const content = renderInline(heading[2], `h${blockKey}`);
      blocks.push(
        level <= 2 ? (
          <h3 key={blockKey++}>{content}</h3>
        ) : (
          <h4 key={blockKey++}>{content}</h4>
        )
      );
      i++;
      continue;
    }

    if (line.includes("|") && i + 1 < lines.length && TABLE_SEPARATOR.test(lines[i + 1])) {
      const headerCells = splitRow(line);
      const rows: string[][] = [];
      i += 2;
      while (i < lines.length && lines[i].includes("|")) {
        rows.push(splitRow(lines[i]));
        i++;
      }
      blocks.push(
        <div key={blockKey++} className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                {headerCells.map((cell, ci) => (
                  <th key={ci}>{renderInline(cell.trim(), `th-${blockKey}-${ci}`)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row, ri) => (
                <tr key={ri}>
                  {row.map((cell, ci) => (
                    <td key={ci}>{renderInline(cell.trim(), `td-${blockKey}-${ri}-${ci}`)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
      continue;
    }

    if (/^\s*[-*•]\s+/.test(line)) {
      const items: ReactNode[] = [];
      while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
        items.push(
          <li key={`ul-${i}`}>{renderInline(lines[i].replace(/^\s*[-*•]\s+/, ""), `uli-${i}`)}</li>
        );
        i++;
      }
      blocks.push(<ul key={blockKey++}>{items}</ul>);
      continue;
    }

    if (/^\s*\d+\.\s+/.test(line)) {
      const items: ReactNode[] = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(
          <li key={`ol-${i}`}>{renderInline(lines[i].replace(/^\s*\d+\.\s+/, ""), `oli-${i}`)}</li>
        );
        i++;
      }
      blocks.push(<ol key={blockKey++}>{items}</ol>);
      continue;
    }

    const para: string[] = [line];
    i++;
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^(#{1,4}\s|\s*[-*•]\s|\s*\d+\.\s|\|)/.test(lines[i])
    ) {
      para.push(lines[i]);
      i++;
    }
    blocks.push(<p key={blockKey++}>{renderInline(para.join(" "), `p${blockKey}`)}</p>);
  }

  return <div className="report-body">{blocks}</div>;
}
