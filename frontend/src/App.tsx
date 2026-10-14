export default function App() {
  return (
    <div className="grid h-full grid-cols-[340px_1fr_340px] gap-3 p-3">
      <aside className="panel p-4" aria-label="Chat">
        <h2 className="label">Chat</h2>
      </aside>
      <main className="panel p-4" aria-label="Map">
        <h2 className="label">Map</h2>
      </main>
      <aside className="panel p-4" aria-label="Trace">
        <h2 className="label">How this answer was made</h2>
      </aside>
    </div>
  );
}
