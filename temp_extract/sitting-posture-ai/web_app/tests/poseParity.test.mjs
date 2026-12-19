import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { extractFeatures, predict } from '../src/analyser/browser.ts'

const path = new URL('../../tests/fixtures/pose_reference.json', import.meta.url)
const cases = JSON.parse(readFileSync(path, 'utf8'))

for (const { width, height, points, geometry, probabilities } of cases) {
  test(`Python and browser agree on geometry and probabilities at ${width}x${height}`, () => {
    const landmarks = points.map(([x, y, z]) => ({ x, y, z, visibility: 1 }))
    const actual = extractFeatures(landmarks, width, height)
    assert.ok(actual)
    assert.deepEqual(Object.keys(actual), Object.keys(geometry))
    for (const [name, value] of Object.entries(geometry)) {
      assert.ok(Math.abs(actual[name] - value) < 1e-5, name)
    }
    const scores = predict(actual)
    assert.equal(scores.length, probabilities.length)
    scores.forEach((score, i) => assert.ok(Math.abs(score - probabilities[i]) < 1e-5, `class ${i}`))
  })
}
