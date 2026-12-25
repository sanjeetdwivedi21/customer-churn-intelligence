"use client";
import { FormEvent, useState } from "react";
import { useAuth } from "@/lib/auth";

function Splash() {
  const { slow } = useAuth();
  return (
    <div className="auth-wrap"><div className="auth-card center" role="status">
      <div className="spinner" aria-hidden />
      <p className="auth-title">Connecting to the server…</p>
      {slow && <p className="auth-hint">The server is waking up. This can take up to a minute on the first visit, and then it is quick.</p>}
    </div></div>
  );
}

function Unreachable() {
  const { retry } = useAuth();
  return (
    <div className="auth-wrap"><div className="auth-card center" role="alert">
      <p className="auth-title">We could not reach the server</p>
      <p className="auth-hint">Please check your internet connection and try again. If it keeps happening, the service may be down.</p>
      <button className="btn" onClick={retry}>Try again</button>
    </div></div>
  );
}

function LoginScreen() {
  const { login, notice } = useAuth();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [show, setShow] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (busy) return;
    setBusy(true); setError(null);
    const message = await login(username, password);
    if (message) { setError(message); setPassword(""); setBusy(false); }
  };
  return (
    <div className="auth-wrap">
      <form className="auth-card" onSubmit={submit} noValidate>
        <p className="auth-kicker">Customer Churn Intelligence</p>
        <h1 className="auth-title big">Sign in</h1>
        <p className="auth-hint">Enter your details to open the dashboard.</p>
        {notice && !error && <div className="alert warning" role="status">{notice}</div>}
        {error && <div className="alert error" role="alert">{error}</div>}
        <div className="mfield">
          <label htmlFor="auth-user">Username</label>
          <input id="auth-user" className="control light" autoComplete="username" autoFocus autoCapitalize="none" spellCheck={false}
            value={username} onChange={(e) => setUsername(e.target.value)} />
        </div>
        <div className="mfield">
          <label htmlFor="auth-pass">Password</label>
          <div className="pw">
            <input id="auth-pass" className="control light" type={show ? "text" : "password"} autoComplete="current-password"
              value={password} onChange={(e) => setPassword(e.target.value)} />
            <button type="button" className="pw-toggle" onClick={() => setShow(!show)} aria-pressed={show}>{show ? "Hide" : "Show"}</button>
          </div>
        </div>
        <button className="btn" type="submit" disabled={busy || !username.trim() || !password}>{busy ? "Signing in…" : "Sign in"}</button>
      </form>
    </div>
  );
}

/** Shows the dashboard only when the API says no sign-in is needed, or the user is signed in. */
export function AuthGate({ children }: { children: React.ReactNode }) {
  const { phase } = useAuth();
  if (phase === "checking") return <Splash />;
  if (phase === "unreachable") return <Unreachable />;
  if (phase === "login") return <LoginScreen />;
  return <>{children}</>;
}
