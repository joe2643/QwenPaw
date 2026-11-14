import type {
  ChatHistory,
  ChatHistoryPageParams,
  Message,
} from "../../../api/types";

/** Messages asked for per page, counted before the backend splits a message
 *  into display parts (about half as many conversation turns). */
export const HISTORY_PAGE_LIMIT = 30;

export type FetchHistoryPage = (
  chatId: string,
  params: ChatHistoryPageParams,
  signal?: AbortSignal,
) => Promise<ChatHistory>;

interface PagerState {
  /** Oldest message of the first page loaded: a refresh reads from here to
   *  the newest message, so nothing already shown drops out of the list. */
  since: string | null;
  /** Pages loaded by scrolling up, oldest first. */
  older: Message[];
  /** Cursor of the next older page. */
  before: string | null;
  hasMore: boolean;
  loading: Promise<OlderPage | null> | null;
}

export interface OlderPage {
  messages: Message[];
  hasMore: boolean;
}

/**
 * Loads a chat's history a page at a time instead of all of it.
 *
 * Opening a chat reads only its newest page. Scrolling up reads older pages
 * one by one, and a refresh reads from the first page's start to the newest
 * message, with the older pages put back in front. Callers get one growing
 * list and never deal with cursors.
 *
 * A backend without paging ignores the parameters and returns the whole
 * history with no `has_more`, which this treats as a single complete page.
 */
export class HistoryPager {
  private states = new Map<string, PagerState>();
  private readonly fetchPage: FetchHistoryPage;
  private readonly limit: number;

  constructor(fetchPage: FetchHistoryPage, limit = HISTORY_PAGE_LIMIT) {
    this.fetchPage = fetchPage;
    this.limit = limit;
  }

  /** The history to display: the pages loaded so far, up to the newest. */
  async load(chatId: string, signal?: AbortSignal): Promise<ChatHistory> {
    const state = this.states.get(chatId);
    if (state?.since) {
      const history = await this.fetchPage(
        chatId,
        { since: state.since, limit: this.limit },
        signal,
      );
      if (history.since_found && this.states.get(chatId) === state) {
        return {
          ...history,
          messages: [...state.older, ...(history.messages || [])],
        };
      }
      // The first page's start is gone (history cleared or rewound): the
      // backend sent the newest page instead, so start over from it.
      if (this.states.get(chatId) === state) this.start(chatId, history);
      return history;
    }
    const history = await this.fetchPage(chatId, { limit: this.limit }, signal);
    if (this.states.get(chatId) === state) this.start(chatId, history);
    return history;
  }

  /** Whether scrolling up can still load something for this chat. */
  hasOlder(chatId: string): boolean {
    const state = this.states.get(chatId);
    return !!state && state.hasMore && !!state.before;
  }

  /** Load the next older page; null when there is none or the chat's
   *  history was reloaded from scratch meanwhile. */
  loadOlder(chatId: string, signal?: AbortSignal): Promise<OlderPage | null> {
    const state = this.states.get(chatId);
    if (!state || !state.hasMore || !state.before) {
      return Promise.resolve(null);
    }
    if (state.loading) return state.loading;
    const loading = this.fetchPage(
      chatId,
      { before: state.before, limit: this.limit },
      signal,
    )
      .then((history) => {
        if (this.states.get(chatId) !== state) return null;
        const messages = history.messages || [];
        state.older = [...messages, ...state.older];
        state.hasMore =
          !!history.has_more && !!history.oldest_cursor && messages.length > 0;
        state.before = history.oldest_cursor ?? state.before;
        return { messages, hasMore: state.hasMore };
      })
      .finally(() => {
        if (state.loading === loading) state.loading = null;
      });
    state.loading = loading;
    return loading;
  }

  /** Forget what was loaded for one chat, or for all of them. */
  reset(chatId?: string): void {
    if (chatId === undefined) this.states.clear();
    else this.states.delete(chatId);
  }

  private start(chatId: string, history: ChatHistory): void {
    const cursor = history.oldest_cursor ?? null;
    this.states.set(chatId, {
      since: cursor,
      older: [],
      before: cursor,
      hasMore: !!history.has_more && !!cursor,
      loading: null,
    });
  }
}
