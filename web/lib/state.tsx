"use client";
import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { customerExists, Filters, getCustomerIds, getMeta, Meta } from "./api";

type Ctx = {
  meta: Meta | null; error: string | null;
  filters: Filters | null; setFilters: (f: Filters) => void; resetFilters: () => void;
  ids: string[]; count: number | null;
  typed: string; setTyped: (v: string) => void;
  picked: string; setPicked: (v: string) => void;
  chosen: string; customerMissing: boolean;
};
const AppState = createContext<Ctx | null>(null);
export const useApp = () => {
  const ctx = useContext(AppState);
  if (!ctx) throw new Error("useApp outside provider");
  return ctx;
};

export function AppProvider({ children }: { children: React.ReactNode }) {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [filters, setFilters] = useState<Filters | null>(null);
  const [ids, setIds] = useState<string[]>([]);
  const [count, setCount] = useState<number | null>(null);
  const [typed, setTyped] = useState("");
  const [picked, setPicked] = useState("");
  const [typedKnown, setTypedKnown] = useState(true);

  const full = useCallback((m: Meta): Filters => ({ contracts: m.contracts, internet: m.internet, tenure: [0, m.tenure_max] }), []);

  useEffect(() => {
    getMeta().then((m) => { setMeta(m); setFilters(full(m)); })
      .catch((e) => setError(`Could not reach the API (${e.message}). Check NEXT_PUBLIC_API_URL.`));
  }, [full]);

  // Customer list for the picker, highest risk first, follows the filters.
  useEffect(() => {
    if (!filters) return;
    const ctl = new AbortController();
    const t = setTimeout(() => {
      getCustomerIds(filters, ctl.signal).then((r) => { setIds(r.ids); setCount(r.count); })
        .catch((e) => { if (e.name !== "AbortError") setError(String(e.message)); });
    }, 150);
    return () => { clearTimeout(t); ctl.abort(); };
  }, [filters]);

  const id = typed.trim();
  useEffect(() => {
    if (!id) { setTypedKnown(true); return; }
    let live = true;
    const t = setTimeout(() => customerExists(id).then((ok) => live && setTypedKnown(ok)).catch(() => {}), 200);
    return () => { live = false; clearTimeout(t); };
  }, [id]);

  const chosen = id || (ids.includes(picked) ? picked : ids[0] ?? "");
  const value = useMemo<Ctx>(() => ({
    meta, error, filters, setFilters, resetFilters: () => meta && setFilters(full(meta)),
    ids, count, typed, setTyped, picked, setPicked, chosen, customerMissing: !!id && !typedKnown,
  }), [meta, error, filters, ids, count, typed, picked, chosen, id, typedKnown, full]);
  return <AppState.Provider value={value}>{children}</AppState.Provider>;
}
