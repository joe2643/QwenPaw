// Analytics disabled in this fork.
export const GA_ID = "";

export function loadGoogleAnalytics(_id: string) {
  // No-op: Google Analytics disabled.
}

export function trackPageView(_pagePath: string, _pageTitle?: string) {
  // No-op: Google Analytics disabled.
}

export function trackBlogPostView(_params: {
  slug: string;
  title: string;
  lang: string;
}) {
  // No-op: Google Analytics disabled.
}

export function trackEvent(
  _eventName: string,
  _params?: Record<string, string | number | boolean>,
) {
  // No-op: Google Analytics disabled.
}

export function trackHeroQuickTryClick() {
  // No-op: Google Analytics disabled.
}
