import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { POSTURES, TemporalSmoother } from '../src/analyser/temporalSmoother.ts'

const model = JSON.parse(readFileSync(new URL('../src/analyser/model-a-browser.json', import.meta.url), 'utf8'))
const good = [0.8, 0.06, 0.08, 0.06]
const slouch = [0.05, 0.05, 0.85, 0.05]
const slump = [0.05, 0.05, 0.05, 0.85]

test('class order matches the released classifier', () => {
  assert.deepEqual([...POSTURES], model.classes)
})

test('EMA initializes immediately, then weights every class by 0.3 / 0.7', () => {
  const smoother = new TemporalSmoother()
  assert.equal(smoother.update(good), 'good')
  assert.deepEqual(smoother.probabilities(), good)
  assert.equal(smoother.update(slouch), 'good')
  assert.deepEqual(smoother.probabilities(), good.map((value, i) => 0.3 * slouch[i] + 0.7 * value))
  assert.equal(smoother.update(slouch), 'slouching')
})

test('15 missed detections reset history; a detected frame resets the miss count', () => {
  const smoother = new TemporalSmoother()
  smoother.update(good)
  for (let i = 0; i < 14; i++) assert.equal(smoother.missed(), 'good')
  smoother.update(good)
  for (let i = 0; i < 14; i++) assert.equal(smoother.missed(), 'good')
  assert.equal(smoother.missed(), null)
  assert.equal(smoother.probabilities(), null)
  assert.equal(smoother.update(slump), 'slumping')
})

test('alpha 1 gives raw class; ties resolve to the first class as NumPy argmax does', () => {
  const smoother = new TemporalSmoother(1)
  assert.equal(smoother.update(slump), 'slumping')
  assert.equal(smoother.update([0.25, 0.25, 0.25, 0.25]), 'good')
})

test('invalid configuration or probability vectors fail explicitly', () => {
  assert.throws(() => new TemporalSmoother(0))
  assert.throws(() => new TemporalSmoother(0.3, 0))
  const smoother = new TemporalSmoother()
  for (const invalid of [[1, 0], [NaN, 0, 0, 1], [-1, 0, 0, 1]]) {
    assert.throws(() => smoother.update(invalid))
  }
})

test('browser exactly follows the shared Python EMA reference sequence', () => {
  const reference = JSON.parse(readFileSync(new URL('../../tests/fixtures/ema_reference.json', import.meta.url), 'utf8'))
  const smoother = new TemporalSmoother(reference.alpha, reference.reset_after)
  for (const step of reference.steps) {
    const label = step.input === null ? smoother.missed() : smoother.update(step.input)
    assert.equal(label, step.label)
    const actual = smoother.probabilities()
    if (step.state === null) assert.equal(actual, null)
    else {
      assert.equal(actual.length, step.state.length)
      actual.forEach((value, index) => assert.ok(Math.abs(value - step.state[index]) <= 1e-12))
    }
  }
})
