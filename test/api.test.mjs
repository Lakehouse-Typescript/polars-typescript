import { test } from "node:test";
import assert from "node:assert/strict";
import * as pl from "polars-typescript";
const { DataFrame, Series, col, lit } = pl;

test("Series arithmetic and predicates preserve names and propagate nulls", () => {
  const s = new Series("reading", [1, null, 4]);
  const cases = [
    ["sub", 2, [-1, null, 2]],
    ["div", 2, [0.5, null, 2]],
    ["mod", 3, [1, null, 1]],
    ["eq", 1, [true, null, false]],
    ["ne", 1, [false, null, true]],
    ["eqMissing", null, [false, true, false]],
    ["ge", 1, [true, null, true]],
    ["lt", 4, [true, null, false]],
    ["le", 4, [true, null, true]],
    ["isIn", [1, null], [true, null, false]],
    ["fillNull", 3, [1, 3, 4]],
  ];
  for (const [method, arg, expected] of cases) {
    const result = s[method](arg);
    assert.equal(result.name, "reading");
    assert.deepEqual(result.toArray(), expected, method);
  }
  assert.deepEqual([...s], [1, null, 4]);
  assert.deepEqual(s.isNull().toArray(), [false, true, false]);
  assert.deepEqual(s.isUnique().toArray(), [true, true, true]);
  assert.deepEqual(s.isDuplicated().toArray(), [false, false, false]);
  assert.deepEqual(s.isFinite().toArray(), [true, null, true]);
  assert.deepEqual(s.isNan().toArray(), [false, null, false]);
  assert.deepEqual(s.dropNulls().toArray(), [1, 4]);
  assert.deepEqual(s.backwardFill().toArray(), [1, 4, 4]);
  assert.deepEqual(s.fillNan(2).toArray(), s.toArray());
  assert.equal(s.nUnique(), 3);
  assert.equal(s.nullCount(), 1);
  assert.equal(s.product(), 4);
  assert.equal(s.min(), 1);
  assert.equal(s.max(), 4);
  assert.deepEqual(s.sqrt().toArray(), [1, null, 2]);
  assert.deepEqual(s.cumProd().toArray(), [1, null, 4]);
  assert.deepEqual(s.slice(-2).toArray(), [null, 4]);
  assert.deepEqual(s.tail(1).toArray(), [4]);
  assert.deepEqual(s.head(1).toArray(), [1]);
  assert.deepEqual(s.topK(1).toArray(), [4]);
  assert.deepEqual(s.bottomK(1).toArray(), [1]);
  assert.deepEqual(s.reverse().toArray(), [4, null, 1]);
  assert.deepEqual(s.sort().toArray(), [null, 1, 4]);
  assert.deepEqual(new Series([10, 15, 30]).pctChange().toArray(), [
    null,
    0.5,
    1,
  ]);
  const mask = new Series([true, null, false]);
  assert.deepEqual(mask.and(false).toArray(), [false, false, false]);
  assert.deepEqual(mask.or(true).toArray(), [true, true, true]);
  assert.deepEqual(mask.xor(true).toArray(), [false, null, true]);
  assert.deepEqual(mask.not().toArray(), [false, null, true]);
});
test("numeric expressions, finite checks and aggregate shortcuts", () => {
  const df = pl.fromDict({ x: [1, 2, 4], y: [7, 3, 2] });
  for (const [name, expected] of Object.entries({
    sum: 7,
    min: 1,
    max: 4,
    median: 2,
    mean: 7 / 3,
    count: 3,
    nUnique: 3,
    first: 1,
    last: 4,
  })) {
    assert.equal(df.select(pl[name]("x")).item(), expected, name);
  }
  const x = col("x");
  assert.deepEqual(df.select(x.neg()).toObject(), { x: [-1, -2, -4] });
  assert.deepEqual(df.select(x.log(2)).toObject(), { x: [0, 1, 2] });
  assert.deepEqual(df.select(x.exp()).toObject(), {
    x: [Math.E, Math.exp(2), Math.exp(4)],
  });
  assert.deepEqual(
    df.select(x.div(3).floor(), x.div(3).ceil().alias("ceil")).rows(),
    [
      [0, 1],
      [0, 1],
      [1, 2],
    ],
  );
  assert.deepEqual(
    df.select(x.rollingMedian(2), x.rollingVar(2).alias("var")).rows(),
    [
      [null, null],
      [1.5, 0.5],
      [3, 2],
    ],
  );
  assert.deepEqual(df.select(x.reverse().tail(2)).rows(), [[2], [1]]);
  assert.deepEqual(df.select(x.implode()).item(), [1, 2, 4]);
  assert.deepEqual(df.select(x.neMissing(2)).rows(), [[true], [false], [true]]);
  assert.deepEqual(df.select(x.mapElements((v) => v * 3, "Int32")).rows(), [
    [3],
    [6],
    [12],
  ]);
  assert.deepEqual(
    df
      .select(
        pl.minHorizontal("x", "y"),
        pl.maxHorizontal("x", "y").alias("max"),
      )
      .rows(),
    [
      [1, 7],
      [2, 3],
      [2, 4],
    ],
  );
  assert.deepEqual(df.select(pl.cs.integer().name.prefix("int_")).columns, [
    "int_x",
    "int_y",
  ]);
  assert.deepEqual(
    df.select(pl.cs.startsWith("x"), pl.cs.endsWith("y")).columns,
    ["x", "y"],
  );
  assert.deepEqual(
    df.select(pl.cs.numeric().name.map((s) => s.toUpperCase())).columns,
    ["X", "Y"],
  );
  const floats = new DataFrame({ x: [NaN, null, Infinity, 0, -Infinity] });
  assert.deepEqual(floats.select(x.isInfinite()).toObject(), {
    x: [false, null, true, false, true],
  });
  assert.deepEqual(floats.filter(x.isNotNan()).toObject(), {
    x: [Infinity, 0, -Infinity],
  });
  assert.deepEqual(floats.select(x.dropNans().dropNulls()).toObject(), {
    x: [Infinity, 0, -Infinity],
  });
});
test("string, calendar, nested list and struct namespaces", () => {
  const text = new Series([" A.b.b ", null]).str.stripChars();
  assert.deepEqual(text.str.toLowercase().toArray(), ["a.b.b", null]);
  assert.deepEqual(text.str.toUppercase().toArray(), ["A.B.B", null]);
  assert.deepEqual(text.str.startsWith("A").toArray(), [true, null]);
  assert.deepEqual(text.str.endsWith(".b").toArray(), [true, null]);
  assert.deepEqual(text.str.stripPrefix("A.").str.stripSuffix(".b").toArray(), [
    "b",
    null,
  ]);
  assert.deepEqual(text.str.replace(".", "/", { literal: true }).toArray(), [
    "A/b.b",
    null,
  ]);
  assert.deepEqual(text.str.extractAll(/[A-Za-z]/).toArray(), [
    ["A", "b", "b"],
    null,
  ]);
  assert.deepEqual(text.str.countMatches("b").toArray(), [2, null]);
  const dt = new Series([new Date("2024-08-05T01:02:03.456Z")]).dt;
  for (const [part, value] of Object.entries({
    year: 2024,
    quarter: 3,
    month: 8,
    day: 5,
    hour: 1,
    minute: 2,
    second: 3,
    millisecond: 456,
  })) {
    assert.equal(dt[part]().item(), value);
  }
  assert.deepEqual(dt.date().item(), new Date("2024-08-05"));
  const list = new Series([[2, 1, 2, null], null]).list;
  assert.deepEqual(list.last().toArray(), [null, null]);
  assert.deepEqual(list.slice(-2).toArray(), [[2, null], null]);
  assert.deepEqual(list.reverse().toArray(), [[null, 2, 1, 2], null]);
  assert.deepEqual(list.sort().toArray(), [[null, 1, 2, 2], null]);
  assert.deepEqual(list.unique().toArray(), [[2, 1, null], null]);
  assert.deepEqual(list.contains(null).toArray(), [true, null]);
  assert.deepEqual(list.min().toArray(), [1, null]);
  assert.deepEqual(list.max().toArray(), [2, null]);
  assert.deepEqual(list.nUnique().toArray(), [3, null]);
  assert.deepEqual(new Series([{ x: 1 }, null]).struct.field("x").toArray(), [
    1,
    null,
  ]);
  const frame = new DataFrame({ x: [[1, 2], [3]], y: [[4], null] });
  assert.deepEqual(frame.select(pl.concatList("x", "y")).toObject(), {
    x: [[1, 2, 4], null],
  });
});
test("frame composition, group shortcuts and lazy results agree", async () => {
  const df = pl.fromRecords([
    { k: 1, x: 4 },
    { k: 1, x: 6 },
    { k: 2, x: null },
    { k: 2, x: 9 },
  ]);
  assert.equal(df.clear().isEmpty(), true);
  assert.deepEqual([...df.iterRows()], df.toDicts());
  assert.deepEqual(df.toJSON(), df.toRecords());
  assert.deepEqual(df.clone().toObject(), df.toObject());
  assert.equal(
    df.pipe((f) => f.height),
    4,
  );
  assert.deepEqual(df.withColumn(new Series("y", [1, 2, 3, 4])).columns, [
    "k",
    "x",
    "y",
  ]);
  assert.deepEqual(df.hstack([new Series("y", [1, 2, 3, 4])]).columns, [
    "k",
    "x",
    "y",
  ]);
  assert.deepEqual(df.hstack(new DataFrame({ y: [1, 2, 3, 4] })).columns, [
    "k",
    "x",
    "y",
  ]);
  for (const fn of [
    (f) => f.withColumn(lit(1).alias("v")).drop("k").rename({ x: "a" }),
    (f) => f.topK(2, "x"),
    (f) => f.bottomK(2, "x"),
    (f) => f.shift(2),
    (f) => f.reverse().tail(2),
    (f) => f.cast({ x: "Float64" }).fillNull(5).fillNan(3).dropNans(),
    (f) => f.pipe((g) => g.filter(col("x").isNotNull())),
    (f) => f.unpivot({ index: "k" }),
    (f) => f.select(pl.struct("k", "x").alias("obj")).unnest("obj"),
    (f) => f.groupBy("k").agg(col("x")).explode("x"),
    (f) => f.groupByDynamic("k", { every: "1i" }).agg(col("x").sum()),
    (f) => f.joinAsOf(new DataFrame({ k: [1, 2], v: [10, 20] }), { on: "k" }),
    ...["sum", "mean", "min", "max", "first", "last", "head", "tail"].map(
      (op) => (f) => f.groupBy("k")[op](),
    ),
  ]) {
    const eager = fn(df),
      result = await fn(df.lazy()).collect({ batchSize: 1 });
    assert.deepEqual(result.toObject(), eager.toObject());
    assert.deepEqual(result.schema, eager.schema);
  }
});
