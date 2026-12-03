import { useEffect } from "react";

import type { SelectedCitation } from "../types/investigation";

interface CitationModalProps {
  selected: SelectedCitation | null;
  onClose: () => void;
}

export function CitationModal({ selected, onClose }: CitationModalProps) {
  useEffect(() => {
    if (!selected) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [selected, onClose]);

  if (!selected) return null;

  const { citation, detail } = selected;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-xs"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Citation Evidence Inspector"
    >
      <div
        className="w-full max-w-2xl rounded-2xl border border-slate-700 bg-slate-900 p-6 shadow-2xl space-y-4 max-h-[85vh] flex flex-col"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-4 border-b border-slate-800 pb-3">
          <div>
            <span className="text-[11px] font-semibold uppercase tracking-wider text-indigo-300">
              Evidence Source Inspector
            </span>
            <h2 className="mt-1 font-mono text-sm font-semibold text-white break-all">
              {citation}
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs font-medium text-slate-200 hover:bg-slate-700 cursor-pointer"
          >
            Close
          </button>
        </div>

        {detail ? (
          <>
            <dl className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-2">
              <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                <dt className="text-slate-400">Source Type</dt>
                <dd className="mt-1 font-mono font-medium uppercase text-indigo-200">
                  {detail.source_type}
                </dd>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                <dt className="text-slate-400">File / Dataset Path</dt>
                <dd className="mt-1 font-mono text-slate-100 break-all">{detail.source_file}</dd>
              </div>
              {detail.source_record_id && (
                <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                  <dt className="text-slate-400">Record / Location</dt>
                  <dd className="mt-1 font-mono text-slate-100">{detail.source_record_id}</dd>
                </div>
              )}
              {detail.timestamp_utc && (
                <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                  <dt className="text-slate-400">Timestamp (UTC)</dt>
                  <dd className="mt-1 font-mono text-slate-100">{detail.timestamp_utc}</dd>
                </div>
              )}
            </dl>

            <div className="flex-1 min-h-0 flex flex-col space-y-1.5">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Retrieved Evidence Text
              </span>
              <pre className="flex-1 overflow-y-auto whitespace-pre-wrap rounded-xl border border-slate-800 bg-slate-950 p-4 font-mono text-xs leading-relaxed text-slate-200">
                {detail.content}
              </pre>
            </div>
          </>
        ) : (
          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4 text-xs text-slate-300 leading-relaxed">
            Detailed evidence text for <span className="font-mono text-indigo-200">{citation}</span>{" "}
            was not included in this API payload.
          </div>
        )}
      </div>
    </div>
  );
}
