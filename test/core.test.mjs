import { test } from "node:test";
import assert from "node:assert/strict";
import {
  DataFrame,
  Series,
  List,
  Struct,
  col,
  all,
  lit,
  len,
  cs,
  when,
  struct,
  concatList,
  concatStr,
  coalesce,
  anyHorizontal,
  allHorizontal,
  sumHorizontal,
  meanHorizontal,
  ShapeError,
  SchemaError,
  ComputeError,
  DuplicateError,
  ColumnNotFoundError,
  InvalidOperationError,
} from "polars-typescript";

test("row and column construction keeps order, fills missing cells and checks lengths", () => {
  const df = new DataFrame([{ x: 1 }, { y: "foo", x: 2 }, { y: "bar" }]);
  assert.deepEqual(df.shape, [3, 2]);
  assert.deepEqual(df.columns, ["x", "y"]);
  assert.deepEqual(df.rows(), [
    [1, null],
    [2, "foo"],
    [null, "bar"],
  ]);
  assert.deepEqual(df.row(-1), { x: null, y: "bar" });
  assert.deepEqual(df.toObject(), { x: [1, 2, null], y: [null, "foo", "bar"] });
  assert.throws(() => df.item(), ShapeError);
  assert.throws(() => df.row(-4), RangeError);
  assert.throws(() => new DataFrame({ x: [1, 2], y: [0] }), ShapeError);
  assert.throws(() => new DataFrame({ x: [1, true] }), SchemaError);
  assert.throws(() => df.getColumn("z"), ColumnNotFoundError);
  assert.throws(() => df.rename({ x: "y" }), DuplicateError);
  assert.throws(() => df.select("x", "x"), DuplicateError);
  assert.throws(
    () => new DataFrame([new Series("x", [1]), new Series("x", [2])]),
    DuplicateError,
  );
});
test("typed arrays, exact integers, explicit casts and nullable schema", () => {
  const df = new DataFrame(
    {
      a: new Int32Array([1, 2]),
      b: new BigInt64Array([9007199254740993n, -1n]),
      c: ["1", "broken"],
    },
    { schema: { c: "Int32", d: "Boolean" }, strict: false },
  );
  assert.deepEqual(df.schema, {
    a: "Int32",
    b: "Int64",
    c: "Int32",
    d: "Boolean",
  });
  assert.deepEqual(df.select(col("b").add(1)).toObject(), {
    b: [9007199254740994n, 0n],
  });
  assert.deepEqual(df.select(col("c").isNull()).toObject(), {
    c: [false, true],
  });
  assert.equal(df.select(col("b").sum()).item(), 9007199254740992n);
  assert.deepEqual(df.clear().schema, df.schema);
  assert.throws(() => new Series(["bad"]).cast("Int32"), ComputeError);
  assert.throws(
    () => new Series(["18446744073709551616"]).cast("UInt64"),
    ComputeError,
  );
  assert.throws(
    () => new Series([Number.MAX_SAFE_INTEGER + 1]).cast("Int64"),
    ComputeError,
  );
  assert.deepEqual(
    new Series(["18446744073709551615"]).cast("UInt64").toArray(),
    [18446744073709551615n],
  );
});
test("nested and mutable input and output cells are isolated", () => {
  const date = new Date("2026-02-15T00:00Z"),
    buf = new Uint8Array([1]),
    o = { list: [date] };
  const df = new DataFrame({ date: [date], obj: [o], bytes: [buf] });
  date.setUTCFullYear(2000);
  buf[0] = 100;
  o.list.length = 0;
  const row = df.row(0);
  row.date.setUTCFullYear(1999);
  row.obj.list[0].setUTCFullYear(1998);
  row.bytes[0] = 99;
  assert.deepEqual(df.row(0), {
    date: new Date("2026-02-15T00:00Z"),
    obj: { list: [new Date("2026-02-15T00:00Z")] },
    bytes: new Uint8Array([1]),
  });
  assert.deepEqual(df.schema.obj, Struct({ list: List("Datetime") }));
});
test("literal column names include prototype and separator strings", () => {
  const input = Object.fromEntries([
    ["__proto__", [1, 2]],
    ["constructor", ["x", "y"]],
    ["a.b", [true, null]],
  ]);
  const df = new DataFrame(input);
  assert.deepEqual(df.toObject(), input);
  assert.deepEqual(
    df.select("__proto__").toObject(),
    Object.fromEntries([["__proto__", [1, 2]]]),
  );
  assert.equal(
    df.groupBy("constructor").agg(col("__proto__").sum()).item(1, "__proto__"),
    2,
  );
});
test("projections distinguish scalar, row and variable length results", () => {
  const df = new DataFrame({ a: [1, 2, 3] });
  assert.deepEqual(df.select(lit(7), len()).rows(), [[7, 3]]);
  assert.deepEqual(df.select("a", col("a").mean().alias("avg")).rows(), [
    [1, 2],
    [2, 2],
    [3, 2],
  ]);
  assert.deepEqual(df.select().shape, [0, 0]);
  assert.deepEqual(df.drop("a").shape, [3, 0]);
  assert.deepEqual(df.head(0).select("a", len()).shape, [0, 2]);
  assert.deepEqual(df.head(0).select(col("a").sum(), len()).rows(), [[0, 0]]);
  assert.deepEqual(
    df.withColumns(col("a").add(1), col("a").mul(2).alias("prev")).rows(),
    [
      [2, 2],
      [3, 4],
      [4, 6],
    ],
  );
  assert.throws(
    () => df.withColumns(col("a").alias("b"), col("b").alias("c")),
    ColumnNotFoundError,
  );
  assert.throws(() => df.withColumns(col("a").head(1)), ShapeError);
  assert.throws(() => df.select("a", col("a").head(1).alias("b")), ShapeError);
  assert.deepEqual(df.select(col("a").filter(col("a").gt(1)).sum()).item(), 5);
});
test("selectors expand in order, including grouped aggregations", () => {
  const df = new DataFrame({
    g: [1, 1, 2],
    x: [1, 2, 3],
    y: [2, 3, 4],
    s: ["a", "b", "c"],
  });
  assert.deepEqual(
    df.select(cs.numeric().exclude("g").sum().name.suffix("_total")).toObject(),
    { x_total: [6], y_total: [9] },
  );
  assert.deepEqual(
    df.groupBy("g").agg(cs.numeric().sum(), cs.string()).toObject(),
    { g: [1, 2], x: [3, 3], y: [5, 4], s: [["a", "b"], ["c"]] },
  );
  assert.deepEqual(df.select(all().exclude(["x", "y"])).columns, ["g", "s"]);
  assert.deepEqual(df.select(col(["x", "y"]).add(1)).rows(), [
    [2, 3],
    [3, 4],
    [4, 5],
  ]);
  assert.deepEqual(df.select(cs.matches(/^[xy]$/g)).columns, ["x", "y"]);
});
test("filter accepts boolean columns, masks and multiple predicates", () => {
  const df = new DataFrame({
    id: [0, 1, 2, 3],
    yes: [true, null, true, false],
  });
  assert.deepEqual(df.filter(col("yes"), col("id").gt(0)).toObject(), {
    id: [2],
    yes: [true],
  });
  assert.deepEqual(
    df.filter([true, null, false, true]).getColumn("id").toArray(),
    [0, 3],
  );
  assert.deepEqual(df.filter(df.getColumn("id").gt(1)).rows(), [
    [2, true],
    [3, false],
  ]);
  assert.throws(() => df.filter([true]), ShapeError);
  assert.throws(() => df.filter(col("id")), InvalidOperationError);
});
test("Kleene logic, equality with null and conditional branch typing", () => {
  const df = new DataFrame({
    a: [true, false, null, null],
    b: [null, null, false, true],
  });
  const a = col("a"),
    b = col("b");
  assert.deepEqual(
    df.select(a.and(b), a.or(b).alias("or"), a.eqMissing(b).alias("eq")).rows(),
    [
      [null, true, false],
      [false, null, false],
      [false, null, false],
      [null, true, false],
    ],
  );
  assert.deepEqual(
    df.select(when(a).then("yes").otherwise("no").alias("label")).toObject(),
    { label: ["yes", "no", "no", "no"] },
  );
  assert.deepEqual(
    df
      .select(anyHorizontal("a", "b"), allHorizontal("a", "b").alias("all"))
      .rows(),
    [
      [true, null],
      [null, false],
      [null, false],
      [true, null],
    ],
  );
  assert.equal(new Series([false, null]).any(false), null);
  assert.equal(new Series([false, null]).all(false), false);
  assert.equal(new Series([true, null]).all(false), null);
});
test("NaN remains distinct from null throughout aggregates, filters and fills", () => {
  const df = new DataFrame({ x: [null, NaN, 1, -1, Infinity, NaN] });
  const x = col("x");
  assert.deepEqual(
    df
      .select(x.count(), x.nullCount().alias("nulls"), x.nUnique().alias("n"))
      .rows(),
    [[5, 1, 5]],
  );
  assert.deepEqual(df.select(x.isNan()).toObject(), {
    x: [null, true, false, false, false, true],
  });
  assert.deepEqual(df.filter(x.eq(NaN)).shape, [2, 1]);
  assert.deepEqual(df.fillNan(2).fillNull(0).toObject(), {
    x: [0, 2, 1, -1, Infinity, 2],
  });
  assert.deepEqual(df.dropNans().dropNulls().toObject(), {
    x: [1, -1, Infinity],
  });
  assert.ok(Number.isNaN(df.select(x.sum()).item()));
  assert.equal(df.select(x.min()).item(), -1);
  assert.deepEqual(
    df.sort("x", { descending: true, nullsLast: true }).toObject(),
    { x: [NaN, NaN, Infinity, 1, -1, null] },
  );
});
test("horizontal folds, struct projection, concatenation, coalesce", () => {
  const df = new DataFrame({ a: [1, null, 3], b: [2, null, null] });
  assert.deepEqual(
    df
      .select(
        sumHorizontal("a", "b"),
        meanHorizontal("a", "b").alias("avg"),
        coalesce("b", "a", lit(-1)),
      )
      .rows(),
    [
      [3, 1.5, 2],
      [0, null, -1],
      [3, 3, 3],
    ],
  );
  assert.deepEqual(df.select(concatList("a", "b")).toObject(), {
    a: [
      [1, 2],
      [null, null],
      [3, null],
    ],
  });
  assert.deepEqual(
    df
      .select(concatStr(["a", "b"], { separator: "/", ignoreNulls: true }))
      .toObject(),
    { a: ["1/2", "", "3"] },
  );
  const nested = df.select(struct("a", "b").alias("obj"));
  assert.deepEqual(nested.unnest("obj").toObject(), df.toObject());
  assert.deepEqual(nested.select(col("obj").struct.field("a")).toObject(), {
    a: [1, null, 3],
  });
});
test("Series operations share column semantics", () => {
  const s = new Series("price", [1, null, 5, 6]);
  assert.equal(s.name, "price");
  assert.equal(s.length, 4);
  assert.deepEqual(s.toFrame().shape, [4, 1]);
  assert.deepEqual(s.forwardFill().diff().toList(), [null, 0, 4, 1]);
  assert.deepEqual(s.interpolate().toArray(), [1, 3, 5, 6]);
  assert.deepEqual(s.mul(new Series([2, 3, null, 4])).toArray(), [
    2,
    null,
    null,
    24,
  ]);
  assert.deepEqual(s.filter(s.isNotNull()).toArray(), [1, 5, 6]);
  assert.deepEqual(s.unique().toArray(), [1, null, 5, 6]);
  assert.equal(s.get(-1), 6);
  assert.equal(s.mean(), 4);
  assert.equal(s.quantile(0.5), 5);
  assert.equal(s.var(), 7);
  assert.equal(s.std(), Math.sqrt(7));
  assert.throws(() => s.add(new Series([1, 2])), ShapeError);
});
test("typed arrays preserve physical types for whole floats and empty arrays", () => {
  const df = new DataFrame({
    floats: new Float64Array([1, 2]),
    uint: new Uint32Array([1, 2]),
    wide: new BigUint64Array([1n, 2n]),
  });
  assert.deepEqual(df.schema, {
    floats: "Float64",
    uint: "UInt32",
    wide: "UInt64",
  });
  assert.equal(new Series(new Float32Array(0)).dtype, "Float64");
  assert.deepEqual(new Series([1n, 18446744073709551615n]).dtype, "UInt64");
  assert.deepEqual(
    new Series(["1.5", "2e3", "+4", "-5"])
      .cast("Int32", { strict: false })
      .toArray(),
    [null, null, 4, -5],
  );
  assert.equal(new Series([1]).equals(new Series(["1"])), false);
  assert.equal(
    new Series([3]).pow(22).item(),
    Number(BigInt.asIntN(32, 3n ** 22n)),
  );
  assert.throws(() => new Series([1]).pow(-1), InvalidOperationError);
});
