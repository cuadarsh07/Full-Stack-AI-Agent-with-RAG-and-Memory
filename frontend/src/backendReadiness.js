// Render free-tier services may be asleep when the frontend is opened.
const DEFAULT_TIMEOUT_MS = 120_000
const DEFAULT_ATTEMPT_MS = 15_000
const DEFAULT_RETRY_MS = 2_000

export function createBackendReadiness({
  baseUrl,
  fetchImpl = (...args) => fetch(...args),
  timeoutMs = DEFAULT_TIMEOUT_MS,
  attemptMs = DEFAULT_ATTEMPT_MS,
  retryMs = DEFAULT_RETRY_MS,
}) {
  const healthUrl = baseUrl.replace(/\/+$/, '') + '/health/mcp'
  let inFlight = null

  async function poll() {
    const deadline = Date.now() + timeoutMs

    while (Date.now() < deadline) {
      const controller = new AbortController()
      const timeout = setTimeout(
        () => controller.abort(),
        Math.min(attemptMs, deadline - Date.now()),
      )

      try {
        const response = await fetchImpl(healthUrl, {
          method: 'GET',
          mode: 'cors',
          cache: 'no-store',
          signal: controller.signal,
        })
        if (response.ok) {
          const health = await response.json()
          // FastAPI can serve requests when optional MCP is unavailable.
          // Never mistake Render's HTML loading page for a ready API.
          if (
            typeof health?.status === 'string' &&
            typeof health.ready === 'boolean' &&
            (!health.required || health.ready)
          ) {
            return
          }
        }
      } catch {
        // Cold starts may initially return a network/CORS error or time out.
      } finally {
        clearTimeout(timeout)
      }

      const remaining = deadline - Date.now()
      if (remaining > 0) {
        await new Promise((resolve) => setTimeout(resolve, Math.min(retryMs, remaining)))
      }
    }

    throw new Error('The cloud backend is taking longer than expected to wake up. Please try again.')
  }

  // Share an ongoing wake-up across page load, chat and feedback.
  // Recheck on each later request because Render can go back to sleep.
  return function ensureBackendReady() {
    if (!inFlight) {
      inFlight = poll().finally(() => {
        inFlight = null
      })
    }
    return inFlight
  }
}
