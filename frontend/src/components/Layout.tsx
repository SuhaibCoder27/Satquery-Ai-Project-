import { useEffect, useState } from "react";
import { NavLink, Outlet } from "react-router-dom";

import { api } from "../api";
import { useStore } from "../store";
import type { ModelStatus } from "../types";
import { Badge } from "./ui";

const NAV = [
  { to: "/", label: "Analyse", end: true },
  { to: "/change", label: "Change studio" },
  { to: "/live", label: "Live data" },
  { to: "/watch", label: "Watch areas" },
  { to: "/history", label: "History" },
  { to: "/models", label: "Model status" },
  { to: "/evaluation", label: "Evaluation" },
  { to: "/about", label: "About" },
];

function Logo() {
  return (
    <svg width="26" height="26" viewBox="0 0 32 32" aria-hidden>
      <rect width="32" height="32" rx="7" fill="rgb(var(--accent))" />
      <circle cx="16" cy="16" r="8" fill="none" stroke="rgb(var(--accent-ink))" strokeWidth="2" />
      <path d="M16 4v6M16 22v6M4 16h6M22 16h6" stroke="rgb(var(--accent-ink))" strokeWidth="2" strokeLinecap="round" />
      <circle cx="16" cy="16" r="2.4" fill="rgb(var(--accent-ink))" />
    </svg>
  );
}

function StatusChips() {
  const [st, setSt] = useState<ModelStatus | null>(null);
  const [down, setDown] = useState(false);
  useEffect(() => {
    let alive = true;
    const load = () =>
      api
        .modelStatus()
        .then((s) => alive && (setSt(s), setDown(false)))
        .catch(() => alive && setDown(true));
    void load();
    const t = setInterval(load, 30000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, []);
  if (down) return <Badge tone="danger" title="The backend on port 8000 did not respond">backend offline</Badge>;
  if (!st) return null;
  return (
    <div className="hidden items-center gap-1.5 lg:flex">
      <Badge tone={st.llm.available ? "ok" : "warn"} title={st.llm.reason ?? `Ollama model ${st.llm.model}`}>
        {st.llm.available ? `LLM ${st.llm.model}` : "LLM offline: rule router"}
      </Badge>
      <Badge title={st.cuda ? "CUDA available" : "No GPU: CPU inference"}>{st.profile} profile</Badge>
    </div>
  );
}

/** Count of unacknowledged watch-area alerts; silent when the backend or live mode is unavailable. */
function AlertBadge() {
  const [n, setN] = useState(0);
  useEffect(() => {
    let alive = true;
    const load = () =>
      api
        .alerts()
        .then((a) => alive && setN(a.length))
        .catch(() => alive && setN(0));
    void load();
    const t = setInterval(load, 60000);
    window.addEventListener("satquery-alerts-changed", load);
    return () => {
      alive = false;
      clearInterval(t);
      window.removeEventListener("satquery-alerts-changed", load);
    };
  }, []);
  if (!n) return null;
  return (
    <NavLink to="/watch" className="rounded-full border border-warn/50 bg-warn/10 px-2 py-0.5 text-xs font-medium text-warn" aria-label={`${n} watch area alerts`}>
      {n} alert{n === 1 ? "" : "s"}
    </NavLink>
  );
}

export default function Layout() {
  const { theme, toggleTheme } = useStore();
  return (
    <div className="flex h-full flex-col">
      <header className="flex items-center gap-4 border-b border-line bg-panel px-4 py-2">
        <div className="flex items-center gap-2">
          <Logo />
          <span className="font-display text-base font-semibold tracking-tight">SatQuery <span className="text-accent">AI</span></span>
        </div>
        <nav aria-label="Main" className="flex gap-1">
          {NAV.map((n) => (
            <NavLink
              key={n.to}
              to={n.to}
              end={n.end}
              className={({ isActive }) =>
                `rounded-md px-3 py-1.5 text-sm font-medium transition-colors ${isActive ? "bg-accent/15 text-accent" : "text-muted hover:text-ink"}`
              }
            >
              {n.label}
            </NavLink>
          ))}
        </nav>
        <div className="ml-auto flex items-center gap-3">
          <AlertBadge />
          <StatusChips />
          <button className="btn px-2" onClick={toggleTheme} aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}>
            {theme === "dark" ? "☀ Light" : "☾ Dark"}
          </button>
        </div>
      </header>
      <div className="min-h-0 flex-1">
        <Outlet />
      </div>
    </div>
  );
}
