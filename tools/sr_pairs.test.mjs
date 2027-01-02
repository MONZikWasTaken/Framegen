import assert from 'node:assert/strict';
import test from 'node:test';
import { testPairs } from '../web/sr_pairs.mjs';

test('SR evaluates held-out pairs only and rejects missing or mismatched references', () => {
  const pair = { split: 'test', lr: 'test/000001_lr.png', hr: 'test/000001_hr.png' };
  const select = (...pairs) => testPairs({ scale: 2, pairs });
  assert.deepEqual(select({ split: 'train' }, pair), [pair]);
  assert.throws(() => select({ split: 'train' }), /No test/);
  assert.throws(() => select({ ...pair, hr: 'test/000002_hr.png' }), /matching/);
  assert.throws(() => select({ ...pair, lr: '../train/000001_lr.png' }), /matching/);
  assert.throws(() => testPairs({ scale: 4, pairs: [pair] }), /2x/);
});
