import { test } from "node:test";
import assert from "node:assert/strict";
import {
  DataFrame,
  col,
  len,
  concat,
  ShapeError,
  ComputeError,
  DuplicateError,
  SchemaError,
  InvalidOperationError,
} from "polars-typescript";
const left = new DataFrame({ id: [1, 2, 2, null], v: ["a", "b", "c", "d"] });
const right = new DataFrame({ id: [2, 2, 3, null], v: ["x", "y", "z", "n"] });
test("join strategies handle duplicate keys, output names and missing keys", () => {
  const join = (how, opts = {}) => left.join(right, { on: "id", how, ...opts });
  assert.deepEqual(join("inner").rows(), [
    [2, "b", "x"],
    [2, "b", "y"],
    [2, "c", "x"],
    [2, "c", "y"],
  ]);
  assert.deepEqual(join("left").rows(), [
    [1, "a", null],
    [2, "b", "x"],
    [2, "b", "y"],
    [2, "c", "x"],
    [2, "c", "y"],
    [null, "d", null],
  ]);
  assert.deepEqual(join("right").rows(), [
    ["b", 2, "x"],
    ["c", 2, "x"],
    ["b", 2, "y"],
    ["c", 2, "y"],
    [null, 3, "z"],
    [null, null, "n"],
  ]);
  assert.deepEqual(join("full").columns, ["id", "v", "id_right", "v_right"]);
  assert.deepEqual(join("full", { coalesce: true }).rows().slice(-2), [
    [3, null, "z"],
    [null, null, "n"],
  ]);
  assert.deepEqual(join("semi").rows(), [
    [2, "b"],
    [2, "c"],
  ]);
  assert.deepEqual(join("anti", { nullsEqual: true }).rows(), [[1, "a"]]);
  assert.deepEqual(join("inner", { nullsEqual: true, suffix: "_r" }).row(-1), {
    id: null,
    v: "d",
    v_r: "n",
  });
  assert.equal(left.join(right, { how: "cross" }).height, 16);
  assert.deepEqual(
    left.join(right.rename({ id: "other" }), { leftOn: "id", rightOn: "other" })
      .columns,
    ["id", "v", "v_right"],
  );
  assert.deepEqual(left.join(right.clear(), { how: "left", on: "id" }).schema, {
    id: "Int32",
    v: "String",
    v_right: "String",
  });
  assert.throws(() => join("inner", { validate: "m:1" }), ComputeError);
  assert.throws(() => join("inner", { validate: "1:m" }), ComputeError);
  assert.throws(() => join("inner", { suffix: "" }), DuplicateError);
  assert.throws(
    () => left.join(right, { how: "cross", on: "id" }),
    InvalidOperationError,
  );
  assert.throws(
    () => left.join(right, { leftOn: "id", rightOn: "v" }),
    SchemaError,
  );
});
test("composite keys are structural and delimiter-safe", () => {
  const df = new DataFrame({
    a: ["1,2", "1", "1,2", null, null],
    b: ["3", "2,3", "3", "", null],
    v: [1, 2, 3, 4, 5],
  });
  assert.deepEqual(df.groupBy("a", "b").agg(col("v").sum(), len()).rows(), [
    ["1,2", "3", 4, 2],
    ["1", "2,3", 2, 1],
    [null, "", 4, 1],
    [null, null, 5, 1],
  ]);
  assert.equal(df.join(df, { on: ["a", "b"], nullsEqual: true }).height, 7);
  assert.deepEqual(
    df
      .unique({ subset: ["a", "b"], keep: "last" })
      .getColumn("v")
      .toArray(),
    [2, 3, 4, 5],
  );
  assert.deepEqual(
    df.unique({ subset: "a", keep: "none" }).getColumn("v").toArray(),
    [2],
  );
  assert.deepEqual(df.groupBy("a").tail(1).getColumn("v").toArray(), [3, 2, 5]);
  assert.deepEqual(df.groupBy("a").head(0).schema, df.schema);
});
test("as-of matching honors groups, ties, direction, exact matches, tolerance and order", () => {
  const events = new DataFrame({
    g: ["a", "b", "a", "b", "a"],
    time: [1, 1, 3, 4, 7],
  });
  const prices = new DataFrame({
    g: ["b", "a", "a", "a"],
    time: [2, 3, 3, 5],
    price: [40, 20, 21, 30],
  });
  const asof = (opts) =>
    events
      .joinAsOf(prices, { on: "time", by: "g", ...opts })
      .getColumn("price")
      .toArray();
  assert.deepEqual(asof({}), [null, null, 21, 40, 30]);
  assert.deepEqual(asof({ strategy: "forward" }), [20, 40, 20, null, null]);
  assert.deepEqual(asof({ strategy: "nearest", tolerance: 1 }), [
    null,
    40,
    21,
    null,
    null,
  ]);
  assert.deepEqual(asof({ allowExactMatches: false }), [
    null,
    null,
    null,
    40,
    30,
  ]);
  assert.throws(
    () => events.reverse().joinAsOf(prices, { on: "time", by: "g" }),
    ComputeError,
  );
  const a = new DataFrame({ time: [9007199254740995n] });
  const b = new DataFrame({
    time: [9007199254740994n, 9007199254740996n],
    which: ["past", "future"],
  });
  assert.equal(
    a
      .joinAsOf(b, { on: "time", strategy: "nearest", tolerance: 1n })
      .item(0, "which"),
    "future",
  );
});
test("dynamic groups span gaps, overlaps, boundaries and sorted partitions", () => {
  const df = new DataFrame({ t: [0, 1, 2, 3, 8], v: [1, 2, 3, 4, 5] });
  assert.deepEqual(
    df
      .groupByDynamic("t", {
        every: "2i",
        period: "3i",
        includeBoundaries: true,
      })
      .agg(col("v").sum())
      .rows(),
    [
      [0, 3, 0, 6],
      [2, 5, 2, 7],
      [6, 9, 6, 5],
      [8, 11, 8, 5],
    ],
  );
  assert.deepEqual(
    df.groupByDynamic("t", { every: 2, closed: "right" }).len().rows(),
    [
      [-2, 1],
      [0, 2],
      [2, 1],
      [6, 1],
    ],
  );
  assert.throws(
    () => df.reverse().groupByDynamic("t", { every: 1 }).len(),
    ComputeError,
  );
  const times = new DataFrame({
    date: [new Date(1), new Date(90000000)],
    v: [1, 3],
  });
  assert.deepEqual(
    times.groupByDynamic("date", { every: "1d" }).agg(col("v").sum()).rows(),
    [
      [new Date(0), 1],
      [new Date(86400000), 3],
    ],
  );
  assert.deepEqual(
    new DataFrame({ t: [0, 1_000_000_000] })
      .groupByDynamic("t", { every: 1 })
      .len()
      .rows(),
    [
      [0, 1],
      [1_000_000_000, 1],
    ],
  );
});
test("stable multi-key sort, negative slices, indices, and zero dimensions", () => {
  const df = new DataFrame({
    a: ["a", "a", "a", "b"],
    b: [2, 2, null, 1],
    row: [0, 1, 2, 3],
  });
  assert.deepEqual(
    df
      .sort(["a", "b"], { descending: [true, false], nullsLast: [false, true] })
      .getColumn("row")
      .toArray(),
    [3, 0, 1, 2],
  );
  assert.deepEqual(df.slice(-2, 1).withRowIndex("idx", 9).row(0), {
    idx: 9,
    a: "a",
    b: null,
    row: 2,
  });
  assert.deepEqual(df.gather([1, -1, 1]).getColumn("row").toArray(), [1, 3, 1]);
  assert.deepEqual(df.tail(0).shape, [0, 3]);
  assert.deepEqual(new DataFrame([{}, {}]).shape, [2, 0]);
  assert.throws(() => df.sort(["a", "b"], { descending: [true] }), ShapeError);
  assert.throws(() => df.withRowIndex("row"), DuplicateError);
});
test("concat aligns column names, widens explicitly and pads missing cells", () => {
  const a = new DataFrame({ a: [1, 2] }),
    b = new DataFrame({ b: ["x"] }),
    c = new DataFrame({ a: [3.5] });
  assert.deepEqual(concat([a, b], { how: "diagonal" }).rows(), [
    [1, null],
    [2, null],
    [null, "x"],
  ]);
  assert.deepEqual(concat([a, b], { how: "horizontal" }).rows(), [
    [1, "x"],
    [2, null],
  ]);
  assert.deepEqual(concat([a, c], { how: "verticalRelaxed" }).schema, {
    a: "Float64",
  });
  assert.throws(() => a.vstack(c), SchemaError);
  assert.throws(() => concat([a, b]), SchemaError);
  assert.throws(() => concat([a, a], { how: "horizontal" }), DuplicateError);
});
test("explode uses list length and distinguishes empty from null", () => {
  const df = new DataFrame({ k: [1, 2, 3, 4], v: [[1, 2], [], null, [null]] });
  assert.deepEqual(df.explode("v").rows(), [
    [1, 1],
    [1, 2],
    [3, null],
    [4, null],
  ]);
  assert.deepEqual(
    df.explode("v", { keepNulls: false, emptyAsNull: true }).rows(),
    [
      [1, 1],
      [1, 2],
      [2, null],
      [4, null],
    ],
  );
  assert.throws(
    () => new DataFrame({ a: [[1]], b: [[1, 2]] }).explode(["a", "b"]),
    ShapeError,
  );
});
test("pivot aggregates duplicates and unpivot keeps variable order", () => {
  const df = new DataFrame({
    g: ["a", "a", "b"],
    x: ["tea", "tea", "coffee"],
    v: [1, 2, 3],
  });
  const opts = { on: "x", index: "g", values: "v" };
  assert.throws(() => df.pivot(opts), ComputeError);
  const wide = df.pivot({ ...opts, aggregateFunction: "sum" });
  assert.deepEqual(wide.rows(), [
    ["a", 3, 0],
    ["b", 0, 3],
  ]);
  assert.deepEqual(wide.unpivot({ index: "g" }).rows(), [
    ["a", "tea", 3],
    ["b", "tea", 0],
    ["a", "coffee", 0],
    ["b", "coffee", 3],
  ]);
});
