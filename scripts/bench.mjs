import assert from "node:assert/strict";
import { DataFrame, col, len, scanBatches } from "polars-typescript";

const rows = Number(process.argv[2] ?? 1_000_000);
const size = 4096;
if (!Number.isSafeInteger(rows) || rows < 1)
  throw new RangeError("Choose a positive row count");
let total = 0,
  kept = 0,
  peak = 0;
function* input() {
  for (let start = 0; start < rows; start += size) {
    const count = Math.min(rows - start, size);
    const group = new Int32Array(count),
      units = new Int32Array(count),
      price = new Int32Array(count);
    for (let i = 0; i < count; i++) {
      group[i] = (start + i) % 100;
      units[i] = (start + i) % 7;
      price[i] = (start + i) % 19;
      if (units[i] > 0) {
        kept++;
        total += units[i] * price[i];
      }
    }
    yield new DataFrame({ group, units, price });
    peak = Math.max(peak, process.memoryUsage().heapUsed);
  }
}
const query = scanBatches(
  { group: "Int32", units: "Int32", price: "Int32" },
  input,
)
  .filter(col("units").gt(0))
  .withColumns(col("units").mul(col("price")).alias("value"))
  .groupBy("group")
  .agg(col("value").sum(), len())
  .sort("group");
assert.match(query.explain(), /streaming aggregate/);
const start = performance.now();
const result = await query.collect({ batchSize: size });
const ms = performance.now() - start;
assert.equal(result.getColumn("value").cast("Float64").sum(), total);
assert.equal(result.getColumn("len").sum(), kept);
console.log(
  JSON.stringify({
    rows,
    kept,
    groups: result.height,
    ms: Math.round(ms),
    rowsPerSecond: Math.round((rows * 1000) / ms),
    sampledHeapMiB: Number((peak / 1048576).toFixed(1)),
    total,
  }),
);
