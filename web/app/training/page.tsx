import type { Metadata } from "next";
import { AccuracyPanel } from "../accuracy-panel";
import { callApi } from "../api";
import { SiteHeader } from "../site-header";
import { Evaluation, type Report } from "./evaluation";

export const dynamic = "force-dynamic";
export const maxDuration = 60;
export const metadata: Metadata = { title: "Beijing Air · Training and evaluation" };

export default async function Page() {
  const report: Report | null = await callApi("/evaluation");

  return (
    <>
      <SiteHeader current="/training" />
      <main className="shell">
        <div className="intro">
          <h1>Training and evaluation</h1>
          <p>How the live models were trained, how well they did, and what was tried.</p>
        </div>
        {report?.evaluation ? (
          <>
            <AccuracyPanel heldOut={{
              start: report.split_boundaries_utc[2], end: report.split_boundaries_utc[3],
              models: { ...report.test, persistence: report.persistence.test },
            }} />
            <Evaluation report={report} />
          </>
        ) : <p className="empty-chart" role="status">The training report is temporarily unavailable.</p>}
        <footer className="site-footer">Errors are in µg/m³ against CAMS PM2.5, which is itself a model estimate.</footer>
      </main>
    </>
  );
}
