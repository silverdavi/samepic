// node web/check.js pairs.bin : scores each pair of raw pictures. Used by check.py.
const fs = require("fs"), dir = __dirname + "/../docs/demo/";
const w = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(dir + "samepic.wasm")), {}).exports;
w._initialize();
new Uint8Array(w.memory.buffer).set(fs.readFileSync(dir + "weights.bin"), w.weights_at());
const f = fs.openSync(process.argv[2]), out = [], head = Buffer.alloc(8);
let k = 0;
while (fs.readSync(f, head, 0, 8) === 8) {
  const a = head.readInt32LE(0), b = head.readInt32LE(4), at = w.room(a * b * 4);
  fs.readSync(f, new Uint8Array(w.memory.buffer, at, a * b * 4), 0, a * b * 4);
  w.open_rgba(k, at, a, b);
  if ((k ^= 1) === 0) { const t = performance.now(), p = w.compare(); out.push([...new Float64Array(w.memory.buffer, p, 14), performance.now() - t]); }
}
console.log(JSON.stringify(out));
