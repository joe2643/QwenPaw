import { useCallback, useEffect, useRef, type RefObject } from "react";
import type { IAgentScopeRuntimeWebUIRef } from "@agentscope-ai/chat";
import sessionApi from "../sessionApi";
import {
  prependOlderHistory,
  readHistoryCursor,
} from "../sessionApi/historyPaging";
import { REVERSE_MESSAGE_SCROLL_SELECTOR } from "../messageScroll";

/** A direct child of the list while the SDK still has loaded messages it
 *  has not shown yet: it reveals them ten at a time as this element scrolls
 *  into view. */
const SDK_LOAD_MORE_SELECTOR = ':scope > [class*="bubble-list-load-more"]';
/** How often to look again without a scroll event: a list too short to
 *  scroll never fires one. */
const CHECK_INTERVAL_MS = 700;
/** Wait this long after a failed load before trying again. */
const RETRY_DELAY_MS = 5000;
/** Load the next page this far before the top is reached. */
const MIN_TOP_MARGIN_PX = 600;

/**
 * Distance from the viewport's top edge to the top of the content. The list
 * is laid out bottom-up, so `scrollTop` is zero at the newest message and
 * grows negative towards older ones.
 */
export function distanceToTop(
  scrollTop: number,
  scrollHeight: number,
  clientHeight: number,
): number {
  return Math.max(0, scrollHeight - clientHeight - Math.abs(scrollTop));
}

/** Whether the reader is close enough to the oldest shown message. */
export function isNearTop(
  scrollTop: number,
  scrollHeight: number,
  clientHeight: number,
): boolean {
  return (
    distanceToTop(scrollTop, scrollHeight, clientHeight) <=
    Math.max(MIN_TOP_MARGIN_PX, clientHeight)
  );
}

/** Whether to ask the backend for an older page now. */
export function shouldLoadOlder(root: ParentNode): boolean {
  const scroller = root.querySelector<HTMLElement>(
    REVERSE_MESSAGE_SCROLL_SELECTOR,
  );
  // A list that is hidden or not laid out yet has no height, and would
  // otherwise always count as being at its top.
  if (!scroller || scroller.clientHeight === 0) return false;
  // The SDK shows what is already loaded first.
  if (scroller.querySelector(SDK_LOAD_MORE_SELECTOR)) return false;
  return isNearTop(
    scroller.scrollTop,
    scroller.scrollHeight,
    scroller.clientHeight,
  );
}

/**
 * Loads older history as the reader scrolls up.
 *
 * A chat opens with only its newest page. When the reader nears the top and
 * the SDK has shown everything loaded so far, the next older page is fetched
 * and put in front of the list. The list is laid out bottom-up, so the
 * messages on screen stay where they are.
 *
 * Where the history continues is read from the list itself (its cards carry
 * the cursor), and a page is only applied to the list it was loaded for.
 *
 * Returns a function that loads the next older page now, whatever the
 * scroll position, for callers that walk the loaded messages and run out
 * (recalling earlier prompts with the arrow keys). It resolves to whether a
 * page was added.
 */
export function useOlderHistory(
  chatRef: RefObject<IAgentScopeRuntimeWebUIRef | null>,
  rootRef: RefObject<HTMLElement | null>,
  sessionId: string,
): () => Promise<boolean> {
  const loadRef = useRef<(now: boolean) => Promise<boolean>>(async () => false);

  useEffect(() => {
    if (!sessionId) return;
    const controller = new AbortController();
    let loading: Promise<boolean> | null = null;
    let retryAfter = 0;

    const load = async (now: boolean): Promise<boolean> => {
      try {
        const messages = chatRef.current?.messages;
        const cursor = readHistoryCursor(
          messages?.getSessionMessages?.(sessionId),
        );
        if (!messages || !cursor?.hasMore) return false;
        if (!now) {
          const root = rootRef.current;
          if (!root || !shouldLoadOlder(root)) return false;
        }
        const page = await sessionApi.loadOlderMessages(
          sessionId,
          cursor.before,
          controller.signal,
        );
        if (!page || controller.signal.aborted) return false;
        messages.setSessionMessages(sessionId, (previous) =>
          prependOlderHistory(previous, page, cursor.before),
        );
        return page.messages.length > 0;
      } catch (error) {
        if (!controller.signal.aborted) {
          console.warn("Failed to load older chat history:", error);
          retryAfter = Date.now() + RETRY_DELAY_MS;
        }
        return false;
      }
    };

    /** One load at a time; a second request joins the one under way. */
    const check = (now = false): Promise<boolean> => {
      if (loading) return loading;
      if (controller.signal.aborted || Date.now() < retryAfter) {
        return Promise.resolve(false);
      }
      const current = load(now).finally(() => {
        if (loading === current) loading = null;
      });
      loading = current;
      return current;
    };
    loadRef.current = check;

    // Scroll events do not bubble; capturing on the document sees the
    // list's, whenever the SDK mounts it. Other scrollers are ignored, and
    // a burst of events checks once per frame.
    let frame = 0;
    const onScroll = (event: Event) => {
      if (frame || !(event.target instanceof Element)) return;
      if (!event.target.matches(REVERSE_MESSAGE_SCROLL_SELECTOR)) return;
      frame = window.requestAnimationFrame(() => {
        frame = 0;
        void check();
      });
    };
    document.addEventListener("scroll", onScroll, {
      capture: true,
      passive: true,
    });
    const timer = window.setInterval(() => void check(), CHECK_INTERVAL_MS);
    return () => {
      controller.abort();
      loadRef.current = async () => false;
      window.clearInterval(timer);
      if (frame) window.cancelAnimationFrame(frame);
      document.removeEventListener("scroll", onScroll, true);
    };
  }, [chatRef, rootRef, sessionId]);

  return useCallback(() => loadRef.current(true), []);
}
