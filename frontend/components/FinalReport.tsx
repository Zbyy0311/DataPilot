import Markdown from "./Markdown";

interface FinalReportProps {
  report: string;
  review: string;
  reviewReason: string;
}

export default function FinalReport({ report, review, reviewReason }: FinalReportProps) {
  if (!report) {
    return (
      <div className="empty-state">
        <strong>暂无报告</strong>
        <span>分析完成后，这里会生成包含关键发现和结论的最终报告。</span>
      </div>
    );
  }
  const badgeClass = review === "PASS" ? "badge success" : "badge revise";
  return (
    <div>
      <div className="review-row">
        <span className={badgeClass}>{review === "PASS" ? "审查通过" : "已修订"}</span>
        {reviewReason && <span className="review-reason">{reviewReason}</span>}
      </div>
      <Markdown text={report} />
    </div>
  );
}
