import { Component, type ErrorInfo, type ReactNode } from "react";

interface Props {
  children: ReactNode;
}
interface State {
  error: Error | null;
}

/** Catches render errors so one broken panel never blanks the whole workstation. */
export default class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("UI error", error, info.componentStack);
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div role="alert" className="m-6 rounded-panel border border-danger/40 bg-danger/10 p-5">
        <h1 className="mb-1 text-lg font-semibold text-danger">Something went wrong in the interface</h1>
        <p className="mb-3 text-sm">{this.state.error.message}</p>
        <button className="btn" onClick={() => this.setState({ error: null })}>Try again</button>{" "}
        <button className="btn" onClick={() => window.location.reload()}>Reload page</button>
      </div>
    );
  }
}
