import { useRef, type ReactNode } from "react";
import { exportPng, exportSvg } from "../lib/exportSvg";

/** A titled card. With `exportName`, PNG/SVG buttons export the first chart inside it. */
export function Panel({ title, sub, exportName, tools, children, className }: {
  title: string;
  sub?: ReactNode;
  exportName?: string;
  tools?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  const body = useRef<HTMLDivElement>(null);
  const svg = () => body.current?.querySelector("svg") ?? null;
  return (
    <section className={`panel ${className ?? ""}`}>
      <div className="panel-head">
        <h3>{title}</h3>
        {sub && <span className="sub">{sub}</span>}
        <div className="tools">
          {tools}
          {exportName && (
            <>
              <button className="btn small" title="Download as PNG"
                onClick={() => { const s = svg(); if (s) exportPng(s, exportName); }}>PNG</button>
              <button className="btn small" title="Download as SVG"
                onClick={() => { const s = svg(); if (s) exportSvg(s, exportName); }}>SVG</button>
            </>
          )}
        </div>
      </div>
      <div ref={body}>{children}</div>
    </section>
  );
}
