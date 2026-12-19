/** Class order and EMA defaults match model_B/predict_b.py. */
export const POSTURES = ['good', 'side_lean', 'slouching', 'slumping'] as const
export type Posture = typeof POSTURES[number]

/**
 * Smooth class probabilities, not just the winning class.
 * State is initialized from the first observation and cleared after 15
 * consecutive missed detections. A new camera session gets a new instance.
 */
export class TemporalSmoother {
  private state: number[] | null = null
  private missedCount = 0

  private readonly alpha: number
  private readonly resetAfter: number

  constructor(alpha = 0.3, resetAfter = 15) {
    if (!(alpha > 0 && alpha <= 1) || !Number.isInteger(resetAfter) || resetAfter < 1) {
      throw new Error('Invalid temporal smoothing settings')
    }
    this.alpha = alpha
    this.resetAfter = resetAfter
  }

  update(probabilities: readonly number[]): Posture {
    if (probabilities.length !== POSTURES.length
      || probabilities.some(value => !Number.isFinite(value) || value < 0)) {
      throw new Error('Invalid class probabilities')
    }
    const previous = this.state
    this.state = probabilities.map((value, i) =>
      previous ? this.alpha * value + (1 - this.alpha) * previous[i] : value,
    )
    this.missedCount = 0
    return this.label()!
  }

  /** Match the Python history reset; the UI can hide feedback during a miss. */
  missed(): Posture | null {
    if (++this.missedCount >= this.resetAfter) this.state = null
    return this.label()
  }

  /** Copy the vector to avoid exposing mutable internal state. */
  probabilities(): number[] | null {
    return this.state?.slice() ?? null
  }

  private label(): Posture | null {
    const scores = this.state
    if (!scores) return null
    return POSTURES[scores.indexOf(Math.max(...scores))]
  }
}
