import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { evaluateOpeg1 } from '@eyeoverthink/sva-gate';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const receiptPath = path.join(ROOT, 'build', 'java-receipt-opeg.json');

const envelope = JSON.parse(fs.readFileSync(receiptPath, 'utf8'));
const res = evaluateOpeg1(envelope);
assert.equal(res.ok, true, `Java -> Node OPEG/1 verification failed: ${JSON.stringify(res)}`);
assert.equal(res.gate, 'pass');
assert.equal(res.receiptFormat, 'sva-er/1');
assert.equal(res.receiptOutcome.deliverable, 'verified');

console.log(JSON.stringify({
  ok: true,
  crossRuntime: 'Java -> @eyeoverthink/sva-gate (Node)',
  gate: res.gate,
  receiptFormat: res.receiptFormat,
  deliverable: res.receiptOutcome.deliverable,
}, null, 2));
