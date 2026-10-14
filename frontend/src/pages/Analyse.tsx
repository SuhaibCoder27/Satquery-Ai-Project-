import ChatPanel from "../components/ChatPanel";
import MapView from "../components/MapView";
import TracePanel from "../components/TracePanel";

export default function Analyse() {
  return (
    <div className="grid h-full grid-cols-[minmax(320px,26%)_minmax(0,1fr)_minmax(320px,26%)] gap-3 p-3">
      <aside className="panel min-h-0 overflow-hidden" aria-label="Chat">
        <ChatPanel />
      </aside>
      <main className="panel min-h-0 overflow-hidden p-1.5" aria-label="Map">
        <MapView />
      </main>
      <aside className="panel min-h-0 overflow-hidden" aria-label="How this answer was made">
        <TracePanel />
      </aside>
    </div>
  );
}
