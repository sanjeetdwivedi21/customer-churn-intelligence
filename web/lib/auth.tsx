"use client";
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { ApiError, getAuthStatus, setAuth, signIn, whoAmI } from "./api";

type Phase = "checking" | "unreachable" | "login" | "ready";
type Ctx = {
  phase: Phase; user: string | null; required: boolean; notice: string | null; slow: boolean;
  login: (username: string, password: string) => Promise<string | null>;   // returns an error message, or null on success
  logout: () => void; retry: () => void;
};
const AuthState = createContext<Ctx | null>(null);
export const useAuth = () => {
  const ctx = useContext(AuthState);
  if (!ctx) throw new Error("useAuth outside provider");
  return ctx;
};

const KEY = "churn_session";
const readStored = (): { token: string; user: string } | null => {
  try { const v = JSON.parse(localStorage.getItem(KEY) ?? "null"); return v?.token ? v : null; } catch { return null; }
};
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [phase, setPhase] = useState<Phase>("checking");
  const [user, setUser] = useState<string | null>(null);
  const [required, setRequired] = useState(true);
  const [notice, setNotice] = useState<string | null>(null);
  const [slow, setSlow] = useState(false);
  const run = useRef(0);

  const endSession = useCallback((message: string | null) => {
    localStorage.removeItem(KEY); setAuth(null); setUser(null); setNotice(message); setPhase("login");
  }, []);

  const start = useCallback(async () => {
    const mine = ++run.current;
    setPhase("checking"); setSlow(false);
    const slowTimer = setTimeout(() => run.current === mine && setSlow(true), 4000);
    try {
      // A sleeping server (free hosting) can take about a minute to answer, so keep trying for a while.
      for (let attempt = 0; attempt < 40; attempt++) {
        if (run.current !== mine) return;
        try {
          const { required: needed } = await getAuthStatus();
          setRequired(needed);
          if (!needed) { setPhase("ready"); return; }
          const stored = readStored();
          if (!stored) { setPhase("login"); return; }
          setAuth(stored.token, () => endSession("Your session has ended. Please sign in again."));
          try { setUser((await whoAmI()).user); setPhase("ready"); }
          catch (e) { if (e instanceof ApiError && e.status === 401) { endSession("Your session has expired. Please sign in again."); } else throw e; }
          return;
        } catch (e) {
          if (e instanceof ApiError && e.status !== 401) { /* server answered with an error: keep trying */ }
          await sleep(3000);
        }
      }
      setPhase("unreachable");
    } finally { clearTimeout(slowTimer); }
  }, [endSession]);

  useEffect(() => { start(); return () => { run.current++; }; }, [start]);

  const login = useCallback(async (username: string, password: string) => {
    try {
      const r = await signIn(username, password);
      localStorage.setItem(KEY, JSON.stringify({ token: r.token, user: r.user }));
      setAuth(r.token, () => endSession("Your session has ended. Please sign in again."));
      setUser(r.user); setNotice(null); setPhase("ready");
      return null;
    } catch (e) {
      return e instanceof ApiError ? e.detail : "Could not reach the server. Please try again.";
    }
  }, [endSession]);

  const value = useMemo<Ctx>(() => ({
    phase, user, required, notice, slow, login, logout: () => endSession(null), retry: start,
  }), [phase, user, required, notice, slow, login, endSession, start]);
  return <AuthState.Provider value={value}>{children}</AuthState.Provider>;
}
