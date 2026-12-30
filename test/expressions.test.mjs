import { test } from "node:test";
import assert from "node:assert/strict";
import {
  DataFrame,
  Series,
  col,
  len,
  lit,
  InvalidOperationError,
  ComputeError,
  List,
} from "polars-typescript";
test("integer division, floor modulo, round half to even and numeric bounds", () => {
  const df = new DataFrame({ a: [-5, 5, 2, null], b: [2, -2, 0, 0] });
  const a = col("a"),
    b = col("b");
  assert.deepEqual(df.select(a.mod(b), a.floorDiv(b).alias("q")).rows(), [
    [1, -3],
    [-1, -3],
    [null, null],
    [null, null],
  ]);
  assert.deepEqual(df.select(a.clip(-2, 3)).toObject(), {
    a: [-2, 3, 2, null],
  });
  assert.deepEqual(
    new Series([-2.5, -1.5, 0.5, 1.5, 2.5]).round().toArray(),
    [-2, -2, 0, 2, 2],
  );
  assert.deepEqual(new Series([-5n, 5n]).floorDiv(2n).toArray(), [-3n, 2n]);
  assert.deepEqual(df.filter(a.isBetween(-5, 2, "right")).toObject(), {
    a: [2],
    b: [0],
  });
  assert.deepEqual(df.select(a.isIn([null, 2])).toObject(), {
    a: [false, false, true, null],
  });
});
test("rank tie strategies, null exclusion, and aggregate interpolation", () => {
  const s = new Series([2, 1, null, 2, 4]);
  for (const [method, ranks] of Object.entries({
    average: [2.5, 1, null, 2.5, 4],
    ordinal: [2, 1, null, 3, 4],
    min: [2, 1, null, 2, 4],
    max: [3, 1, null, 3, 4],
    dense: [2, 1, null, 2, 3],
  })) {
    assert.deepEqual(s.rank(method).toArray(), ranks);
  }
  assert.deepEqual(s.rank("dense", { descending: true }).toArray(), [
    2,
    3,
    null,
    2,
    1,
  ]);
  assert.equal(s.median(), 2);
  assert.equal(s.quantile(0.25, "linear"), 1.75);
  assert.equal(s.quantile(0.75, "midpoint"), 3);
  assert.equal(new Series([2]).std(), null);
  assert.throws(() => s.quantile(1.1), RangeError);
});
test("rolling windows count observed samples and center even window widths", () => {
  const s = new Series([1, null, 3, 5, 7]);
  assert.deepEqual(s.rollingMean(2).toArray(), [null, null, null, 4, 6]);
  assert.deepEqual(
    s.rollingSum(2, { minSamples: 1, center: true }).toArray(),
    [1, 1, 3, 8, 12],
  );
  assert.deepEqual(
    s.rollingMin(3, { minSamples: 1, center: true }).toArray(),
    [1, 1, 3, 3, 5],
  );
  assert.deepEqual(s.rollingStd(2).toArray(), [
    null,
    null,
    null,
    Math.sqrt(2),
    Math.sqrt(2),
  ]);
  assert.deepEqual(s.cumCount().toArray(), [1, 1, 2, 3, 4]);
  assert.deepEqual(s.cumSum(true).toArray(), [16, null, 15, 12, 7]);
  assert.deepEqual(s.shift(-2).toArray(), [3, 5, 7, null, null]);
  assert.throws(() => s.rollingSum(0), RangeError);
  assert.throws(() => s.rollingSum(2, { minSamples: 3 }), RangeError);
});
test("over maps ordered partitions back to original row positions", () => {
  const df = new DataFrame({
    key: ["b", "a", "a", "b", "a"],
    i: [2, 1, 3, 1, 2],
    n: [7, 2, 5, 3, 4],
  });
  const n = col("n");
  const result = df.select(
    n.sum().over("key"),
    n.cumSum().over("key", { orderBy: "i" }).alias("run"),
    len().over("key").alias("size"),
    n.rank("dense", { descending: true }).over("key").alias("rank"),
  );
  assert.deepEqual(result.rows(), [
    [10, 10, 2, 1],
    [11, 2, 3, 3],
    [11, 11, 3, 1],
    [10, 3, 2, 2],
    [11, 6, 3, 2],
  ]);
  assert.deepEqual(
    df.select(n.sort().over("key", { mappingStrategy: "join" })).item(0, 0),
    [3, 7],
  );
  assert.deepEqual(
    df
      .groupBy("key")
      .agg(n.sortBy("i").first(), n.filter(n.gt(3)).sum().alias("sum"))
      .rows(),
    [
      ["b", 3, 7],
      ["a", 2, 9],
    ],
  );
});
test("Unicode and pattern functions distinguish code points, bytes and quoted strings", () => {
  const s = new Series(["🤗ß", "東京", "aa", null]);
  assert.deepEqual(s.str.lenChars().toArray(), [2, 2, 2, null]);
  assert.deepEqual(s.str.lenBytes().toArray(), [6, 6, 2, null]);
  assert.deepEqual(s.str.slice(0, 1).toArray(), ["🤗", "東", "a", null]);
  assert.deepEqual(s.str.contains(/a/g).toArray(), [false, false, true, null]);
  assert.deepEqual(s.str.replaceAll("a", "x").toArray(), [
    "🤗ß",
    "東京",
    "xx",
    null,
  ]);
  assert.deepEqual(s.str.extract("(a+)").toArray(), [null, null, "aa", null]);
  assert.deepEqual(s.str.split("").list.join("-").toArray(), [
    "🤗-ß",
    "東-京",
    "a-a",
    null,
  ]);
  assert.deepEqual(new Series(["..a.."]).str.stripChars(".").toArray(), ["a"]);
  assert.throws(() => new Series([1]).str.lenChars(), InvalidOperationError);
});
test("UTC temporal parsing, date components, leap years, truncation and casts", () => {
  const df = new DataFrame({
    s: ["2024-02-29T23:00:00-02:00", "2025-02-29", null],
  });
  const dt = col("s").str.toDatetime({ strict: false });
  assert.deepEqual(
    df
      .select(
        dt.dt.day(),
        dt.dt.month().alias("m"),
        dt.dt.weekday().alias("w"),
        dt.dt.ordinalDay().alias("d"),
      )
      .rows(),
    [
      [1, 3, 5, 61],
      [null, null, null, null],
      [null, null, null, null],
    ],
  );
  assert.deepEqual(
    df.select(dt.dt.truncate("1d").dt.strftime("%F %T")).toObject(),
    { s: ["2024-03-01 00:00:00", null, null] },
  );
  assert.throws(() => df.select(col("s").str.toDate()), ComputeError);
  assert.equal(new Series([new Date(-1)]).dt.timestamp("us").item(), -1000n);
});
test("list access retains inner types, nullable elements, empty lists and null lists", () => {
  const df = new DataFrame({ x: [[2, 1, null], [], null, [5]] });
  const list = col("x").list;
  assert.deepEqual(
    df
      .select(
        list.len(),
        list.first().alias("first"),
        list.sum().alias("sum"),
        list.mean().alias("avg"),
      )
      .rows(),
    [
      [3, 2, 3, 1.5],
      [0, null, 0, null],
      [null, null, null, null],
      [1, 5, 5, 5],
    ],
  );
  assert.throws(() => df.select(list.get(0)), RangeError);
  assert.deepEqual(df.select(list.get(-1, { nullOnOob: true })).toObject(), {
    x: [null, null, null, 5],
  });
  assert.deepEqual(df.clear().schema, { x: List("Int32") });
  assert.deepEqual(df.select(lit([1, 2]).list.len()).rows(), [[2]]);
});
test("integer edge arithmetic respects signed width and promotes unsigned differences", () => {
  const signed = new Series([-2147483648, 2147483647]);
  assert.deepEqual(signed.diff().toArray(), [null, -1]);
  assert.deepEqual(signed.abs().toArray(), [-2147483648, 2147483647]);
  assert.deepEqual(new Series([-9223372036854775808n, 1n]).diff().toArray(), [
    null,
    -9223372036854775807n,
  ]);
  const unsigned = new Series(new Uint32Array([3, 1])).diff();
  assert.equal(unsigned.dtype, "Int64");
  assert.deepEqual(unsigned.toArray(), [null, -2n]);
  assert.deepEqual(
    new Series([9007199254740993n, -9007199254740992n, 4n])
      .rollingSum(2)
      .toArray(),
    [null, 1n, -9007199254740988n],
  );
});
test("NaN propagates within a rolling window and cumulative extrema resume after NaN", () => {
  const s = new Series([1, NaN, 3, 5]);
  assert.deepEqual(s.cumMax().toArray(), [1, 1, 3, 5]);
  assert.deepEqual(s.cumMin().toArray(), [1, 1, 1, 1]);
  assert.deepEqual(s.rollingMin(2).toArray(), [null, NaN, NaN, 3]);
  assert.deepEqual(s.rollingMax(2).toArray(), [null, NaN, NaN, 5]);
  assert.deepEqual(s.toFrame("x").select(col("x").clip(0, 2)).rows(), [
    [1],
    [NaN],
    [2],
    [2],
  ]);
  assert.equal(
    new DataFrame({ x: [NaN, NaN] }).select(col("x").argMax()).item(),
    0,
  );
});
test("rolling extrema match a slice reference across widths, centering and missing values", () => {
  const values = Array.from({ length: 97 }, (_, i) =>
    i % 7 === 0 ? null : i % 19 === 0 ? NaN : (i * 31) % 23,
  );
  const s = new Series(values);
  for (const n of [1, 2, 3, 10, 30, 100])
    for (const center of [true, false])
      for (const method of ["min", "max"]) {
        const result = s[method === "min" ? "rollingMin" : "rollingMax"](n, {
          center,
          minSamples: 1,
        }).toArray();
        const expected = values.map((_, i) => {
          const start = i - (center ? Math.floor(n / 2) : n - 1);
          const sample = values
            .slice(Math.max(0, start), start + n)
            .filter((x) => x !== null);
          return sample.length ? Math[method](...sample) : null;
        });
        assert.deepEqual(result, expected);
      }
});
test("weekly truncation and dynamic groups start on Monday in UTC", () => {
  const df = new DataFrame({
    d: [new Date("1969-12-31"), new Date("2025-02-02"), new Date("2025-02-03")],
  });
  const expected = [
    new Date("1969-12-29"),
    new Date("2025-01-27"),
    new Date("2025-02-03"),
  ];
  assert.deepEqual(df.getColumn("d").dt.truncate("1w").toArray(), expected);
  assert.deepEqual(
    df.groupByDynamic("d", { every: "1w" }).len().getColumn("d").toArray(),
    expected,
  );
});
