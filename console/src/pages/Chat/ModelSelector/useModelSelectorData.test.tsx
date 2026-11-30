import { act, renderHook, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { ActiveModelsInfo, ProviderInfo } from "../../../api/types";
import { modelSelectorApi } from "./modelSelectorApi";
import { useModelSelectorData } from "./useModelSelectorData";

vi.mock("./modelSelectorApi", () => ({
  modelSelectorApi: {
    loadActiveModels: vi.fn(),
    loadModelSelectorData: vi.fn(),
  },
}));

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((resolvePromise) => {
    resolve = resolvePromise;
  });
  return { promise, resolve };
}

describe("useModelSelectorData", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("keeps initial providers when active refresh finishes first", async () => {
    const initial = deferred<{
      providers: ProviderInfo[] | null;
      activeModels: ActiveModelsInfo | null;
      loadError: boolean;
    }>();
    const refreshed: ActiveModelsInfo = {
      active_llm: { provider_id: "openai", model: "gpt-new" },
    };
    const providers = [
      {
        id: "openai",
        name: "OpenAI",
      } as ProviderInfo,
    ];
    vi.mocked(modelSelectorApi.loadModelSelectorData).mockImplementation(
      (_agent, _source, _session, onProviders, onActiveModels) => {
        onProviders?.(providers);
        return initial.promise.then((result) => {
          if (result.activeModels) onActiveModels?.(result.activeModels);
          return result;
        });
      },
    );
    vi.mocked(modelSelectorApi.loadActiveModels).mockResolvedValue(refreshed);
    const onActiveModels = vi.fn();
    const { result } = renderHook(() =>
      useModelSelectorData({ agentId: "default", onActiveModels }),
    );

    await act(async () => {
      await result.current.refreshActiveModels();
    });
    initial.resolve({
      providers,
      activeModels: {
        active_llm: { provider_id: "openai", model: "gpt-old" },
      },
      loadError: false,
    });

    await waitFor(() => {
      expect(result.current.providers).toEqual(providers);
      expect(result.current.loading).toBe(false);
    });
    expect(result.current.activeModels).toEqual(refreshed);
    expect(onActiveModels).toHaveBeenCalledTimes(1);
    expect(onActiveModels).toHaveBeenCalledWith(refreshed);
  });

  it("does not refetch when onActiveModels changes identity across renders", async () => {
    const initialActive: ActiveModelsInfo = {
      active_llm: { provider_id: "openai", model: "gpt-initial" },
    };
    const refreshedActive: ActiveModelsInfo = {
      active_llm: { provider_id: "openai", model: "gpt-refreshed" },
    };
    const providers = [
      {
        id: "openai",
        name: "OpenAI",
      } as ProviderInfo,
    ];
    vi.mocked(modelSelectorApi.loadModelSelectorData).mockImplementation(
      async (_agent, _source, _session, onProviders, onActive) => {
        onProviders?.(providers);
        onActive?.(initialActive);
        return {
          providers,
          activeModels: initialActive,
          loadError: false,
        };
      },
    );
    vi.mocked(modelSelectorApi.loadActiveModels).mockResolvedValue(
      refreshedActive,
    );

    const firstCallback = vi.fn();
    const secondCallback = vi.fn();
    const { result, rerender } = renderHook(
      ({ onActiveModels }) =>
        useModelSelectorData({ agentId: "default", onActiveModels }),
      { initialProps: { onActiveModels: firstCallback } },
    );

    await waitFor(() => {
      expect(result.current.loading).toBe(false);
      expect(result.current.providers).toEqual(providers);
    });
    expect(modelSelectorApi.loadModelSelectorData).toHaveBeenCalledTimes(1);
    expect(firstCallback).toHaveBeenCalledTimes(1);
    expect(firstCallback).toHaveBeenCalledWith(initialActive);

    rerender({ onActiveModels: secondCallback });

    expect(result.current.loading).toBe(false);
    expect(modelSelectorApi.loadModelSelectorData).toHaveBeenCalledTimes(1);
    expect(secondCallback).not.toHaveBeenCalled();

    await act(async () => {
      await result.current.refreshActiveModels();
    });

    expect(firstCallback).toHaveBeenCalledTimes(1);
    expect(secondCallback).toHaveBeenCalledTimes(1);
    expect(secondCallback).toHaveBeenCalledWith(refreshedActive);
  });
});

it("restores the selected session model and discards late previous results", async () => {
  const old =
    deferred<
      Awaited<ReturnType<typeof modelSelectorApi.loadModelSelectorData>>
    >();
  vi.mocked(modelSelectorApi.loadModelSelectorData).mockImplementation(
    (_agent, _source, scope, _onProviders, onActiveModels) => {
      const response =
        scope?.sessionId === "one"
          ? old.promise
          : Promise.resolve({
              providers: [],
              loadError: false,
              activeModels: {
                active_llm: { provider_id: "p", model: "second" },
              },
            });
      return response.then((result) => {
        if (result.activeModels) onActiveModels?.(result.activeModels);
        return result;
      });
    },
  );
  const onActiveModels = vi.fn();
  const { result, rerender } = renderHook(
    ({ sessionId }) =>
      useModelSelectorData({
        agentId: "a",
        session: { sessionId, chatId: sessionId },
        onActiveModels,
      }),
    { initialProps: { sessionId: "one" } },
  );
  rerender({ sessionId: "two" });
  await waitFor(() =>
    expect(result.current.activeModels?.active_llm?.model).toBe("second"),
  );
  await act(async () =>
    old.resolve({
      providers: [],
      loadError: false,
      activeModels: { active_llm: { provider_id: "p", model: "first" } },
    }),
  );
  expect(result.current.activeModels?.active_llm?.model).toBe("second");
  expect(onActiveModels).toHaveBeenCalledTimes(1);
});
