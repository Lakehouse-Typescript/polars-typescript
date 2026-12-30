import { test } from "node:test";
import assert from "node:assert/strict";
import {
  DataFrame,
  Series,
  col,
  cov,
  corr,
  concat,
  DuplicateError,
  readIpc,
  readParquet,
  fromArrow,
} from "polars-typescript";
test("DataFrame reductions retain all columns and temporal averages return datetimes", async () => {
  const df = new DataFrame({
    x: [1, 2, null],
    flag: [true, false, null],
    name: ["a", "b", "c"],
    d: [new Date(0), new Date(60000), null],
    empty: [null, null, null],
  });
  assert.deepEqual(df.sum().rows(), [[3, 1, null, null, null]]);
  assert.deepEqual(df.mean().rows(), [[1.5, 0.5, null, new Date(30000), null]]);
  assert.deepEqual(df.median().rows(), [
    [1.5, 0.5, null, new Date(30000), null],
  ]);
  assert.deepEqual(df.var().rows(), [[0.5, 0.5, null, null, null]]);
  for (const op of [
    "sum",
    "mean",
    "median",
    "std",
    "var",
    "min",
    "max",
    "count",
    "nullCount",
  ]) {
    const eager = df[op](),
      lazy = await df.lazy()[op]().collect({ batchSize: 1 });
    assert.deepEqual(lazy.toObject(), eager.toObject());
    assert.deepEqual(lazy.schema, eager.schema);
  }
});
test("describe labels statistics, quantiles and mixed column types", () => {
  const df = new DataFrame({
    x: [1, 2, null, 4],
    word: ["a", "c", null, "b"],
    flag: [true, false, true, false],
  });
  const stats = df.describe();
  assert.deepEqual(stats.getColumn("statistic").toArray(), [
    "count",
    "null_count",
    "mean",
    "std",
    "min",
    "25%",
    "50%",
    "75%",
    "max",
  ]);
  assert.deepEqual(stats.getColumn("word").toArray(), [
    "3",
    "1",
    null,
    null,
    "a",
    null,
    null,
    null,
    "c",
  ]);
  assert.deepEqual(stats.getColumn("flag").toArray(), [
    4,
    0,
    0.5,
    null,
    0,
    null,
    null,
    null,
    1,
  ]);
  assert.equal(stats.item(2, "x"), 7 / 3);
  assert.deepEqual(df.describe({ percentiles: [0.5] }).shape, [7, 4]);
  assert.throws(() => df.describe({ percentiles: [1.1] }), RangeError);
});
test("correlation and covariance use complete pairs, including within groups", () => {
  const df = new DataFrame({
    g: ["a", "a", "b", "b"],
    x: [1, 2, null, 4],
    y: [3, 2, 3, 1],
  });
  assert.equal(df.select(cov("x", "y")).item(), -1.5);
  assert.ok(
    Math.abs(df.select(corr("x", "y")).item() + 0.9819805060619657) < 1e-12,
  );
  assert.deepEqual(df.groupBy("g").agg(cov("x", "y")).rows(), [
    ["a", -0.5],
    ["b", null],
  ]);
  assert.equal(df.select(cov(col("x"), col("y"), 0)).item(), -1);
});
test("value counts and modes support nulls, proportions, custom names and tied values", () => {
  const s = new Series("k", ["a", null, null, "b", "a"]);
  assert.deepEqual(s.valueCounts({ sort: true }).rows(), [
    ["a", 2],
    [null, 2],
    ["b", 1],
  ]);
  assert.deepEqual(s.valueCounts({ normalize: true }).rows(), [
    ["a", 0.4],
    [null, 0.4],
    ["b", 0.2],
  ]);
  assert.deepEqual(s.mode().toArray(), ["a", null]);
  assert.throws(() => s.valueCounts({ name: "k" }), DuplicateError);
  assert.deepEqual(
    s
      .toFrame()
      .select(col("k").valueCounts({ name: "n" }))
      .unnest("k").columns,
    ["k", "n"],
  );
});
test("partitioning and uniqueness preserve source order and row alignment", () => {
  const df = new DataFrame({ group: ["a", "b", "a", "a"], x: [1, 3, 1, 2] });
  assert.deepEqual(df.isDuplicated().toArray(), [true, false, true, false]);
  assert.deepEqual(df.isUnique().toArray(), [false, true, false, true]);
  assert.equal(df.nUnique(), 3);
  assert.equal(df.nUnique("group"), 2);
  assert.deepEqual(
    df.partitionBy("group", { includeKey: false }).map((f) => f.toObject()),
    [{ x: [1, 1, 2] }, { x: [3] }],
  );
  assert.deepEqual(concat([...df.iterSlices(3)]).toObject(), df.toObject());
  assert.deepEqual(df.shift(-1).row(-1), { group: null, x: null });
  assert.deepEqual(df.topK(2, "x").getColumn("x").toArray(), [3, 2]);
  assert.deepEqual(df.bottomK(2, "x").getColumn("x").toArray(), [1, 1]);
});
test("columnar instance methods interoperate with standalone readers", async () => {
  const df = new DataFrame({ x: [1, null, 3] });
  assert.deepEqual(fromArrow(df.toArrow()).toObject(), df.toObject());
  assert.deepEqual(readIpc(df.writeIpc()).toObject(), df.toObject());
  assert.deepEqual(
    (await readParquet(df.writeParquet())).toObject(),
    df.toObject(),
  );
});
