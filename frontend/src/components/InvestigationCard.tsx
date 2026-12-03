import { useMemo, useState } from "react";

import type {
  AnswerStatus,
  CitationDetail,
  InvestigateResponse,
} from "../types/investigation";
import { CitationPill, CitationText } from "./CitationText";

interface InvestigationCardProps {
  result: InvestigateResponse;
  onInspectCitation: (citation: string, detail: CitationDetail | null) => void;
}

const STATUS_BADGE: Record<AnswerStatus, { label: string; classes: string }> = {
  answered: {
    label: "Answered",
    classes: "border-emerald-500/40 bg-emerald-500/15 text-emerald-300",
  },
  partial: {
    label: "Partial Evidence",
    classes: "border-amber-500/40 bg-amber-500/15 text-amber-200",
  },
  insufficient_evidence: {
    label: "Insufficient Evidence",
    classes: "border-rose-500/40 bg-rose-500/15 text-rose-200",
  },
};

export function InvestigationCard({
  result,
  onInspectCitation,
}: InvestigationCardProps) {
  const [showSources, setShowSources] = useState(
    Object.keys(result.source_errors).length > 0,
  );

  const detailByCitation = useMemo(() => {
    const map = new Map<string, CitationDetail>();
    for (const item of result.citation_details ?? []) {
      map.set(item.citation, item);
    }
    return map;
  }, [result.citation_details]);

  const groupedCitations = useMemo(() => {
    const groups: Array<{ label: string; citations: string[] }> = [
      { label: "Policy & Financial Docs", citations: [] },
      { label: "SQLite Database", citations: [] },
      { label: "Audit Logs & CSVs", citations: [] },
      { label: "Emails", citations: [] },
      { label: "Slack Logs", citations: [] },
      { label: "Other Sources", citations: [] },
    ];
    for (const cit of result.citations) {
      if (cit.startsWith("[DOC:")) groups[0].citations.push(cit);
      else if (cit.startsWith("[SQL:")) groups[1].citations.push(cit);
      else if (cit.startsWith("[LOG:") || cit.startsWith("[CSV:")) groups[2].citations.push(cit);
      else if (cit.startsWith("[EMAIL:")) groups[3].citations.push(cit);
      else if (cit.startsWith("[SLACK:")) groups[4].citations.push(cit);
      else groups[5].citations.push(cit);
    }
    return groups.filter((g) => g.citations.length > 0);
  }, [result.citations]);

  const handleSelectCitation = (citation: string) => {
    onInspectCitation(citation, detailByCitation.get(citation) ?? null);
  };

  const badge = STATUS_BADGE[result.status];
  const sourceErrorEntries = Object.entries(result.source_errors);
  const hasStructuredClaims =
    result.supported_facts.length > 0 || result.inferences.length > 0;

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/75 p-5 shadow-lg space-y-5">
      {/* Header: Status + Route */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-3">
        <div className="flex flex-wrap items-center gap-2">
          <span
            className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium ${badge.classes}`}
          >
            {badge.label}
          </span>
          <span className="rounded-full border border-slate-700 bg-slate-800/80 px-2.5 py-0.5 font-mono text-[11px] text-slate-300">
            route: {result.route}
          </span>
        </div>
        <span className="text-xs text-slate-400">
          {result.citations.length} verified citation{result.citations.length === 1 ? "" : "s"}
        </span>
      </div>

      {/* Source Retrieval Errors Alert */}
      {sourceErrorEntries.length > 0 && (
        <div className="rounded-xl border border-rose-500/35 bg-rose-950/35 px-4 py-3 text-xs text-rose-200 space-y-1">
          <div className="font-semibold uppercase tracking-wider text-rose-300">
            Source Retrieval Failures
          </div>
          <ul className="list-disc pl-4 space-y-0.5">
            {sourceErrorEntries.map(([source, err]) => (
              <li key={source}>
                <span className="font-mono font-semibold">{source}</span>: {err}
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* 1. Final Answer */}
      <section className="space-y-2">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
          1. Final Answer
        </h3>
        <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4 text-sm leading-relaxed text-slate-100 space-y-3">
          {hasStructuredClaims ? (
            <>
              {result.supported_facts.length > 0 && (
                <ul className="space-y-2 list-disc pl-5">
                  {result.supported_facts.map((fact, idx) => (
                    <li key={idx} className="space-y-1">
                      <span>
                        <CitationText
                          text={fact.statement}
                          onSelectCitation={handleSelectCitation}
                        />
                      </span>{" "}
                      <span className="inline-flex flex-wrap gap-1 align-middle">
                        {fact.citations.map((cit) => (
                          <CitationPill
                            key={cit}
                            citation={cit}
                            onSelect={handleSelectCitation}
                          />
                        ))}
                      </span>
                    </li>
                  ))}
                </ul>
              )}
              {result.inferences.length > 0 && (
                <div className="border-t border-slate-800/80 pt-2.5 space-y-1.5">
                  <div className="text-xs font-semibold uppercase tracking-wider text-amber-300">
                    Inferences
                  </div>
                  <ul className="space-y-1.5 list-disc pl-5 text-amber-100">
                    {result.inferences.map((inf, idx) => (
                      <li key={idx} className="space-y-1">
                        <span>
                          <CitationText
                            text={inf.statement}
                            onSelectCitation={handleSelectCitation}
                          />
                        </span>{" "}
                        <span className="inline-flex flex-wrap gap-1 align-middle">
                          {inf.citations.map((cit) => (
                            <CitationPill
                              key={cit}
                              citation={cit}
                              onSelect={handleSelectCitation}
                            />
                          ))}
                        </span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </>
          ) : (
            <div className="whitespace-pre-wrap">
              <CitationText text={result.answer} onSelectCitation={handleSelectCitation} />
            </div>
          )}
        </div>
      </section>

      {/* 2. Supported Facts */}
      {result.supported_facts.length > 0 && (
        <section className="space-y-2">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-emerald-300/90">
            2. Supported Facts ({result.supported_facts.length})
          </h3>
          <ul className="space-y-2">
            {result.supported_facts.map((fact, idx) => (
              <li
                key={idx}
                className="rounded-xl border border-slate-800 bg-slate-950/45 px-3.5 py-2.5 text-sm text-slate-200 space-y-1.5"
              >
                <p className="leading-relaxed">
                  <CitationText text={fact.statement} onSelectCitation={handleSelectCitation} />
                </p>
                <div className="flex flex-wrap gap-1.5">
                  {fact.citations.map((cit) => (
                    <CitationPill key={cit} citation={cit} onSelect={handleSelectCitation} />
                  ))}
                </div>
              </li>
            ))}
          </ul>
        </section>
      )}

      {/* 3. Inferences */}
      {result.inferences.length > 0 && (
        <section className="space-y-2">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-amber-300/90">
            3. Inferences ({result.inferences.length})
          </h3>
          <ul className="space-y-2">
            {result.inferences.map((inf, idx) => (
              <li
                key={idx}
                className="rounded-xl border border-amber-500/25 bg-amber-950/20 px-3.5 py-2.5 text-sm text-amber-100 space-y-1.5"
              >
                <p className="leading-relaxed">
                  <CitationText text={inf.statement} onSelectCitation={handleSelectCitation} />
                </p>
                <div className="flex flex-wrap gap-1.5">
                  {inf.citations.map((cit) => (
                    <CitationPill key={cit} citation={cit} onSelect={handleSelectCitation} />
                  ))}
                </div>
              </li>
            ))}
          </ul>
        </section>
      )}

      {/* 4. Conflicts or Evidence Gaps */}
      {result.conflicts_or_gaps.length > 0 && (
        <section className="space-y-2">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-rose-300/90">
            4. Conflicts &amp; Evidence Gaps ({result.conflicts_or_gaps.length})
          </h3>
          <ul className="space-y-2">
            {result.conflicts_or_gaps.map((gap, idx) => (
              <li
                key={idx}
                className="rounded-xl border border-rose-500/25 bg-rose-950/20 px-3.5 py-2.5 text-xs leading-relaxed text-rose-100"
              >
                <CitationText text={gap} onSelectCitation={handleSelectCitation} />
              </li>
            ))}
          </ul>
        </section>
      )}

      {/* 5. Supporting Evidence & Verified Citations */}
      <section className="space-y-2">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
          5. Supporting Evidence &amp; Verified Citations
        </h3>
        {groupedCitations.length > 0 ? (
          <div className="rounded-xl border border-slate-800 bg-slate-950/45 p-3.5 space-y-2.5">
            {groupedCitations.map((group) => (
              <div
                key={group.label}
                className="flex flex-wrap items-center gap-2 text-xs"
              >
                <span className="min-w-[155px] font-medium text-slate-300">
                  {group.label}:
                </span>
                <div className="flex flex-wrap gap-1.5">
                  {group.citations.map((cit) => (
                    <CitationPill
                      key={cit}
                      citation={cit}
                      onSelect={handleSelectCitation}
                    />
                  ))}
                </div>
              </div>
            ))}
          </div>
        ) : (
          <p className="text-xs text-slate-500">No verified citations returned.</p>
        )}
      </section>

      {/* 6. Retrieval / Source Status */}
      <section className="border-t border-slate-800/80 pt-3 space-y-2">
        <div className="flex items-center justify-between">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            6. Retrieval &amp; Source Status ({result.selected_sources.join(", ") || "none"})
          </h3>
          <button
            type="button"
            onClick={() => setShowSources((prev) => !prev)}
            className="text-xs font-medium text-indigo-300 hover:text-indigo-200 cursor-pointer"
          >
            {showSources ? "Hide operations" : `Show ${result.source_outcomes.length} operations`}
          </button>
        </div>

        {showSources && (
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
            {result.source_outcomes.map((outcome, idx) => (
              <div
                key={`${outcome.source}-${outcome.operation}-${idx}`}
                className={`rounded-lg border px-3 py-2 text-xs flex items-start justify-between gap-2 ${
                  outcome.ok
                    ? "border-slate-800 bg-slate-950/55 text-slate-300"
                    : "border-rose-500/35 bg-rose-950/30 text-rose-200"
                }`}
              >
                <div className="min-w-0">
                  <div className="font-mono text-[11px] font-semibold text-slate-200 truncate">
                    {outcome.source}: {outcome.operation}
                  </div>
                  {outcome.error && (
                    <div className="mt-0.5 text-[11px] text-rose-300">{outcome.error}</div>
                  )}
                </div>
                <span className="shrink-0 rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[11px] text-slate-300">
                  {outcome.ok ? `${outcome.evidence_count} hits` : "ERROR"}
                </span>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
