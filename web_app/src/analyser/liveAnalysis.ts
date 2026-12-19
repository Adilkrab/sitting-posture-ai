import type { Scan, Scanner } from './browser'
import { TemporalSmoother } from './temporalSmoother.ts'

/** Bound the time spent in each stage, independently of other stages. */
export const ANALYSIS_TIMING = {
  pollMs: 200,
  loadTimeoutMs: 25_000,
  firstScanTimeoutMs: 25_000,
  scanTimeoutMs: 8_000,
  stallTimeoutMs: 5_000,
} as const

type Clock = {
  now: () => number
  schedule: (action: () => void, milliseconds: number) => () => void
}

const realClock: Clock = {
  now: () => performance.now(),
  schedule(action, milliseconds) {
    const timer = setTimeout(action, milliseconds)
    return () => clearTimeout(timer)
  },
}

/**
 * A media playback clock can advance even when the image is frozen. Prefer
 * the browser's decoded-frame callback; older browser builds fall back to
 * currentTime. Both paths also require data for the current frame.
 */
function watchFrames(video: HTMLVideoElement) {
  if (typeof video.requestVideoFrameCallback !== 'function'
    || typeof video.cancelVideoFrameCallback !== 'function') {
    return {
      read: () => video.readyState >= 2 ? video.currentTime : null,
      close: () => {},
    }
  }

  let active = true
  let frames = 0
  let callback = video.requestVideoFrameCallback(onFrame)
  function onFrame() {
    if (!active) return
    frames++
    callback = video.requestVideoFrameCallback(onFrame)
  }

  return {
    read: () => video.readyState >= 2 && frames > 0 ? frames : null,
    close: () => {
      active = false
      video.cancelVideoFrameCallback(callback)
    },
  }
}

type Options = {
  video: HTMLVideoElement
  createScanner: () => Promise<Scanner>
  onScan: (scan: Scan | null) => void
  onError: (message: string) => void
  clock?: Clock
}

/**
 * Own one cancellable analysis session. At most one pose scan runs at a time.
 * Timers distinguish detector loading, inference timeout and absent fresh
 * frames. Every failure stops analysis and lets the caller release the camera.
 * Dependency injection makes timeout/cancellation logic testable without a
 * webcam, network, or real-time delays.
 */
export function startLiveAnalysis({
  video, createScanner, onScan, onError, clock = realClock,
}: Options): () => void {
  let stopped = false
  let scanner: Scanner | undefined
  let cancelPoll: (() => void) | undefined
  let cancelDeadline: (() => void) | undefined
  let stopWatchingFrames: (() => void) | undefined
  const smoother = new TemporalSmoother()

  const closeScanner = (detector: Scanner) => {
    // Cleanup failures must never prevent the camera from being released.
    void Promise.resolve().then(() => detector.close()).catch(() => {})
  }
  const stop = () => {
    if (stopped) return
    stopped = true
    cancelPoll?.()
    cancelDeadline?.()
    try {
      stopWatchingFrames?.()
    } catch {
      // A failed browser callback cancellation must not block cleanup.
    }
    if (scanner) closeScanner(scanner)
    scanner = undefined
  }
  const fail = (message: string) => {
    if (stopped) return
    stop()
    onError(message)
  }
  const setDeadline = (milliseconds: number, message: string) => {
    cancelDeadline?.()
    cancelDeadline = clock.schedule(() => fail(message), milliseconds)
  }
  const detectorError = 'The posture analyser could not load or continue. Check your connection and try again.'
  setDeadline(ANALYSIS_TIMING.loadTimeoutMs, detectorError)

  void (async () => {
    const detector = await createScanner()
    if (stopped) {
      closeScanner(detector)
      return
    }
    scanner = detector
    cancelDeadline?.()
    const frameMonitor = watchFrames(video)
    stopWatchingFrames = frameMonitor.close
    let lastFrame: number | null = null
    let firstScan = true
    let waitingSince = clock.now()

    async function tick() {
      if (stopped) return
      try {
        const frameId = frameMonitor.read()
        if (frameId !== null && frameId !== lastFrame) {
          lastFrame = frameId
          setDeadline(
            firstScan ? ANALYSIS_TIMING.firstScanTimeoutMs : ANALYSIS_TIMING.scanTimeoutMs,
            'The posture analyser stopped responding. Enable the camera to try again.',
          )
          const scan = await detector.scan(video)
          if (stopped) return
          cancelDeadline?.()
          firstScan = false
          waitingSince = clock.now()
          if (scan) {
            onScan({ ...scan, posture: smoother.update(scan.probabilities) })
          } else {
            smoother.missed()
            // Never show stale feedback when no person is currently detected.
            onScan(null)
          }
        } else if (clock.now() - waitingSince >= ANALYSIS_TIMING.stallTimeoutMs) {
          fail('The camera feed stopped updating. Reconnect the camera and try again.')
          return
        }
        if (!stopped) cancelPoll = clock.schedule(() => void tick(), ANALYSIS_TIMING.pollMs)
      } catch {
        fail(detectorError)
      }
    }
    void tick()
  })().catch(() => fail(detectorError))

  return stop
}
