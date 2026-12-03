import assert from 'node:assert/strict'
import { test } from 'node:test'
import { createBackendReadiness } from '../src/backendReadiness.js'

const ready = () => ({ ok: true, json: async () => ({ status: 'ready', ready: true, required: true }) })
const create = (fetchImpl, extra = {}) => createBackendReadiness({
  baseUrl: 'https://example.com/',
  fetchImpl,
  timeoutMs: 1000,
  attemptMs: 50,
  retryMs: 1,
  ...extra,
})

test('retries network errors, non-2xx and HTML before readiness', async () => {
  let calls = 0
  const ensure = create(async (url, options) => {
    assert.equal(url, 'https://example.com/health/mcp')
    assert.equal(options.cache, 'no-store')
    calls++
    if (calls === 1) throw new Error('cold start')
    if (calls === 2) return { ok: false }
    if (calls === 3) return { ok: true, json: async () => { throw new SyntaxError('HTML') } }
    return ready()
  })
  await ensure()
  assert.equal(calls, 4)
})

test('shares concurrent checks and rechecks on later requests', async () => {
  let calls = 0
  const ensure = create(async () => { calls++; return ready() })
  const first = ensure()
  assert.equal(first, ensure())
  await first
  await ensure()
  assert.equal(calls, 2)
})

test('allows optional MCP degradation, but waits for required MCP', async () => {
  let calls = 0
  const ensure = create(async () => {
    calls++
    if (calls === 1) return { ok: true, json: async () => ({ status: 'starting', ready: false, required: true }) }
    return { ok: true, json: async () => ({ status: 'failed', ready: false, required: false }) }
  })
  await ensure()
  assert.equal(calls, 2)
})

test('bounds the wait and allows another attempt after failure', async () => {
  let available = false
  const ensure = create(async () => available ? ready() : { ok: false }, { timeoutMs: 25 })
  await assert.rejects(ensure(), /taking longer/)
  available = true
  await ensure()
})
