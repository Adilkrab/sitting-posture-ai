import assert from 'node:assert/strict'
import { test } from 'node:test'
import { ANALYSIS_TIMING, startLiveAnalysis } from '../src/analyser/liveAnalysis.ts'

/** Drive async work deterministically without real devices, network or waits. */
class FakeClock {
  time = 0
  jobs = new Map()
  sequence = 0
  now = () => this.time
  schedule = (action, ms) => {
    const key = this.sequence++
    this.jobs.set(key, { at: this.time + ms, action })
    return () => this.jobs.delete(key)
  }
  async advance(ms) {
    const until = this.time + ms
    await flush()
    for (;;) {
      const next = [...this.jobs].sort((a, b) => a[1].at - b[1].at)[0]
      if (!next || next[1].at > until) break
      const [key, job] = next
      this.jobs.delete(key)
      this.time = job.at
      job.action()
      await flush()
    }
    this.time = until
    await flush()
  }
}
const flush = () => new Promise(resolve => setImmediate(resolve))
const pending = () => new Promise(() => {})
const scan = (p, posture = 'good') => ({ posture, probabilities: p, width: 640, height: 480, points: [] })
const good = scan([0.8, 0.06, 0.08, 0.06])
const slouch = scan([0.05, 0.05, 0.85, 0.05], 'slouching')
const makeHarness = (options = {}) => {
  const clock = new FakeClock()
  const video = { readyState: 2, currentTime: 0, ...options.video }
  const results = [], errors = []
  let closed = 0, scanned = 0
  const detector = {
    scan: async () => { scanned++; return good },
    close: async () => { closed++ },
    ...options.detector,
  }
  const stop = startLiveAnalysis({
    video, clock,
    createScanner: options.createScanner ?? (async () => detector),
    onScan: value => results.push(value),
    onError: message => errors.push(message),
  })
  return { clock, video, results, errors, stop, detector, closed: () => closed, scanned: () => scanned }
}

test('fresh frames use EMA and a missed detection hides feedback', async () => {
  const h = makeHarness()
  await flush()
  assert.equal(h.results[0].posture, 'good')
  h.detector.scan = async () => slouch
  h.video.currentTime = 1
  await h.clock.advance(ANALYSIS_TIMING.pollMs)
  assert.equal(h.results.at(-1).posture, 'good')
  h.video.currentTime = 2
  await h.clock.advance(ANALYSIS_TIMING.pollMs)
  assert.equal(h.results.at(-1).posture, 'slouching')
  h.detector.scan = async () => null
  h.video.currentTime = 3
  await h.clock.advance(ANALYSIS_TIMING.pollMs)
  assert.equal(h.results.at(-1), null)
  h.stop()
  await flush()
  assert.equal(h.closed(), 1)
  assert.equal(h.clock.jobs.size, 0)
})

test('unchanged camera time triggers stall failure once and stops scanning', async () => {
  const h = makeHarness()
  await flush()
  await h.clock.advance(ANALYSIS_TIMING.stallTimeoutMs + ANALYSIS_TIMING.pollMs)
  assert.equal(h.scanned(), 1)
  assert.equal(h.errors.length, 1)
  assert.match(h.errors[0], /camera feed stopped/)
  assert.equal(h.closed(), 1)
  assert.equal(h.clock.jobs.size, 0)
  h.stop()
  assert.equal(h.errors.length, 1)
})

test('failure while loading, including late resolution, cleans up exactly once', async () => {
  let resolveScanner
  let closed = 0
  const h = makeHarness({ createScanner: () => new Promise(resolve => { resolveScanner = resolve }) })
  await h.clock.advance(ANALYSIS_TIMING.loadTimeoutMs)
  assert.equal(h.errors.length, 1)
  resolveScanner({ scan: async () => { assert.fail('late scanner should never scan') }, close: async () => { closed++ } })
  await flush()
  assert.equal(closed, 1)
  assert.equal(h.clock.jobs.size, 0)
})

test('a hung inference times out, stops and ignores its late result', async () => {
  let resolveScan
  const h = makeHarness({ detector: { scan: () => new Promise(resolve => { resolveScan = resolve }) } })
  await h.clock.advance(ANALYSIS_TIMING.firstScanTimeoutMs)
  assert.match(h.errors[0], /stopped responding/)
  resolveScan(good)
  await flush()
  assert.equal(h.closed(), 1)
  assert.deepEqual(h.results, [])
  assert.equal(h.clock.jobs.size, 0)
})

test('ordinary inference rejection and close rejection are contained', async () => {
  const h = makeHarness({ detector: { scan: async () => { throw Error('broken') }, close: async () => { throw Error('close') } } })
  await flush()
  assert.equal(h.errors.length, 1)
  assert.equal(h.clock.jobs.size, 0)
})

test('manual cancel stops scanning without reporting an error', async () => {
  const h = makeHarness({ detector: { scan: pending } })
  await flush()
  h.stop()
  await h.clock.advance(100_000)
  assert.deepEqual(h.errors, [])
  assert.deepEqual(h.results, [])
  assert.equal(h.closed(), 1)
  assert.equal(h.clock.jobs.size, 0)
})

test('a later scan uses the shorter inference timeout', async () => {
  const h = makeHarness()
  await flush()
  h.detector.scan = pending
  h.video.currentTime = 1
  await h.clock.advance(ANALYSIS_TIMING.pollMs)
  await h.clock.advance(ANALYSIS_TIMING.scanTimeoutMs)
  assert.match(h.errors[0], /stopped responding/)
  assert.equal(h.closed(), 1)
})

test('decoded-frame watchdog catches a frozen feed even when currentTime advances', async () => {
  let callback
  let cancelled = false
  const h = makeHarness({
    video: {
      requestVideoFrameCallback: fn => { callback = fn; return 42 },
      cancelVideoFrameCallback: () => { cancelled = true },
    },
  })
  await flush()
  callback()
  await h.clock.advance(ANALYSIS_TIMING.pollMs)
  assert.equal(h.scanned(), 1)
  for (let i = 0; i <= ANALYSIS_TIMING.stallTimeoutMs / ANALYSIS_TIMING.pollMs; i++) {
    h.video.currentTime += 0.2
    await h.clock.advance(ANALYSIS_TIMING.pollMs)
  }
  assert.match(h.errors[0], /camera feed stopped/)
  assert.equal(h.scanned(), 1)
  assert.equal(h.closed(), 1)
  assert.equal(cancelled, true)
})
