import model from './model-a-browser.json' with { type: 'json' }

import type { Posture } from './temporalSmoother'
export type { Posture } from './temporalSmoother'
type Landmark = { x: number; y: number; z: number; visibility: number }
type Point = { x: number; y: number }
type Pose = {
  setOptions(options: Record<string, number | boolean>): void
  onResults(callback: (result: { poseLandmarks?: Landmark[] }) => void): void
  send(input: { image: HTMLVideoElement }): Promise<void>
  close(): Promise<void>
}
type PoseConstructor = new (config: { locateFile: (name: string) => string }) => Pose
const poseAssets = 'https://cdn.jsdelivr.net/npm/@mediapipe/pose@0.5.1675469404/'
const core = [0, 2, 5, 11, 12]
const required = [...core, 7, 8]
const degrees = 180 / Math.PI
const average = (a: Point, b: Point) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 })
const distance = (a: Point, b: Point) => Math.hypot(a.x - b.x, a.y - b.y)
const roll = (right: Point, left: Point) => Math.atan2(left.y - right.y, left.x - right.x) * degrees

// Port of the 21 E4 inputs in the supplied mediapipe_preprocessing.py.
// Use the unmirrored, uncropped video dimensions (the preview mirror is CSS only).
/** Return raw geometry or null when required points are missing or shoulders coincide. */
export function extractFeatures(points: Landmark[], width: number, height: number) {
  if (!width || !height || core.some(index => !(points[index]?.visibility >= 0.5))
    || required.some(index => !points[index] || ![points[index].x, points[index].y, points[index].z].every(Number.isFinite))) return null
  const xy = (index: number) => ({ x: points[index].x * width, y: points[index].y * height })
  const nose = xy(0)
  const leftEye = xy(2), rightEye = xy(5)
  const leftEar = xy(7), rightEar = xy(8)
  const left = xy(11), right = xy(12)
  const shoulderWidth = distance(left, right)
  if (shoulderWidth < 1e-5) return null
  const shoulders = average(left, right), eyes = average(leftEye, rightEye), ears = average(leftEar, rightEar)
  const depth = (points[11].z + points[12].z) / 2
  const eyeDistance = distance(leftEye, rightEye)
  const widthNorm = shoulderWidth / width
  const tilt = roll(right, left), headRoll = roll(rightEye, leftEye)
  const lean = Math.atan2(nose.x - shoulders.x, shoulders.y - nose.y) * degrees
  const noseOffset = (nose.x - shoulders.x) / shoulderWidth
  const faceSpan = nose.y - eyes.y
  return {
    shoulder_width_norm: widthNorm,
    shoulder_midpoint_x: (points[11].x + points[12].x) / 2,
    shoulder_midpoint_y: (points[11].y + points[12].y) / 2,
    nose_to_shoulder_y: (shoulders.y - nose.y) / shoulderWidth,
    eye_to_shoulder_y: (shoulders.y - eyes.y) / shoulderWidth,
    ear_to_shoulder_y: (shoulders.y - ears.y) / shoulderWidth,
    nose_to_shoulder_z: (points[0].z - depth) / widthNorm,
    eye_to_shoulder_width_ratio: eyeDistance / shoulderWidth,
    ear_to_shoulder_width_ratio: distance(leftEar, rightEar) / shoulderWidth,
    nose_x_offset: noseOffset,
    abs_nose_x_offset: Math.abs(noseOffset),
    eye_x_offset: (eyes.x - shoulders.x) / shoulderWidth,
    shoulder_y_asymmetry: (left.y - right.y) / shoulderWidth,
    shoulder_tilt_deg: tilt,
    abs_shoulder_tilt_deg: Math.abs(tilt),
    head_roll_deg: headRoll,
    abs_head_roll_deg: Math.abs(headRoll),
    neck_lean_deg: lean,
    abs_neck_lean_deg: Math.abs(lean),
    face_vertical_span: faceSpan / shoulderWidth,
    head_pitch_ratio: faceSpan / Math.max(eyeDistance, 1e-5),
  }
}

type Features = NonNullable<ReturnType<typeof extractFeatures>>

function dense(input: number[], weights: number[][], biases: number[]) {
  return biases.map((bias, j) => Math.fround(bias + input.reduce((sum, value, i) => sum + value * weights[i][j], 0)))
}

/** Apply the released medians, z-scores and dense layers in the exported class order. */
export function predict(features: Partial<Features>) {
  const input = model.features.map((name, i) => {
    const value = features[name as keyof Features] ?? NaN
    return Math.fround(((Number.isFinite(value) ? value : model.medians[i]) - model.mean[i]) / model.scale[i])
  })
  const hidden = dense(input, model.hiddenWeights, model.hiddenBias).map(value => Math.max(0, value))
  const logits = dense(hidden, model.outputWeights, model.outputBias)
  const exp = logits.map(value => Math.exp(value - Math.max(...logits)))
  const total = exp.reduce((sum, value) => sum + value, 0)
  return exp.map(value => value / total)
}

let poseScript: Promise<PoseConstructor> | undefined

function loadPose() {
  const getPose = () => (window as Window & { Pose?: PoseConstructor }).Pose
  if (!poseScript) {
    poseScript = new Promise<PoseConstructor>((resolve, reject) => {
      const existing = getPose()
      if (existing) return resolve(existing)
      const script = document.createElement('script')
      const finish = () => {
        window.clearTimeout(timer)
        script.remove()
        const Pose = getPose()
        if (Pose) resolve(Pose)
        else reject(new Error('MediaPipe Pose could not load'))
      }
      const timer = window.setTimeout(finish, 15_000)
      script.src = `${poseAssets}pose.js`
      script.onload = finish
      script.onerror = finish
      document.head.append(script)
    }).catch(error => {
      poseScript = undefined
      throw error
    })
  }
  return poseScript
}

export type Scan = {
  posture: Posture
  /** Raw probabilities in the exported model's class order, before EMA. */
  probabilities: number[]
  width: number
  height: number
  points: Point[]
}

export type Scanner = {
  scan(video: HTMLVideoElement): Promise<Scan | null>
  close(): Promise<void>
}

/** Create one pose detector per camera session. The caller closes it on stop or failure. */
export async function createScanner(): Promise<Scanner> {
  const Pose = await loadPose()
  const pose = new Pose({ locateFile: name => `${poseAssets}${name}` })
  pose.setOptions({
    modelComplexity: 1,
    smoothLandmarks: false,
    enableSegmentation: false,
    minDetectionConfidence: 0.5,
    minTrackingConfidence: 0.5,
  })
  let receive: ((points: Landmark[]) => void) | undefined
  pose.onResults(result => receive?.(result.poseLandmarks ?? []))
  return {
    close: () => pose.close(),
    async scan(video: HTMLVideoElement): Promise<Scan | null> {
      const { videoWidth: width, videoHeight: height } = video
      let scan: Scan | null = null
      receive = points => {
        const features = extractFeatures(points, width, height)
        if (!features) return
        const scores = predict(features)
        if (!scores.every(Number.isFinite)) throw new Error('Invalid posture prediction')
        const best = scores.indexOf(Math.max(...scores))
        scan = { posture: model.classes[best] as Posture, probabilities: scores, width, height, points: core.map(i => points[i]) }
      }
      try {
        await pose.send({ image: video })
        return scan
      } finally {
        receive = undefined
      }
    },
  }
}
