// Vuelca un conjunto de datos generado en JavaScript a un archivo binario (float32)
// para compararlo con python/prng.py.  node tests/dump_dataset.mjs 1000 5 /tmp/js_ds.bin
import fs from 'node:fs';
import { generateDataset } from '../src/prng.js';

const [n, d, out] = [Number(process.argv[2]), Number(process.argv[3]), process.argv[4]];
const ds = generateDataset(n, d);
fs.writeFileSync(out, Buffer.concat([Buffer.from(ds.xt.buffer), Buffer.from(ds.y.buffer)]));
console.log(`escrito ${out}: n=${n} d=${d}`);
