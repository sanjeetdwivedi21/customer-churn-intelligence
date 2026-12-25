"use client";
import { DependencyList, useEffect, useState } from "react";

/** Fetch on mount and whenever `deps` change. Debounced, and cancels the previous request. */
export function useRemote<T>(load: (signal: AbortSignal) => Promise<T>, deps: DependencyList, enabled = true) {
  const [data, setData] = useState<T | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    if (!enabled) return;
    const ctl = new AbortController();
    const t = setTimeout(() => {
      load(ctl.signal).then((d) => { setData(d); setFailed(false); })
        .catch((e) => e.name !== "AbortError" && setFailed(true));
    }, 150);
    return () => { clearTimeout(t); ctl.abort(); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, enabled]);
  return { data, failed };
}
