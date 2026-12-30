import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtemp, rm, readFile, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import * as pl from "polars-typescript";
const { col, len, DataFrame } = pl;
let seed = 314159;
function random(n) {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return Math.floor((seed * n) / 4294967296);
}
function fixture(n) {
  const vector = (fn) => Array.from({ length: n }, fn);
  const number = () => (random(5) === 0 ? null : random(21) - 10);
  return {
    x: vector(number),
    y: vector(number),
    g: vector(() => ["a", "b", "c", null, "A|B", "東京"][random(6)]),
    flag: vector(() => [true, false, null][random(3)]),
  };
}
function cases(data) {
  const df = new DataFrame(data, {
    schema: { x: "Int32", y: "Int32", g: "String", flag: "Boolean" },
  });
  const x = col("x"),
    y = col("y"),
    flag = col("flag");
  return {
    project: df.select(
      x.add(y),
      x.mul(3).sub(1).alias("price"),
      x.isNull().alias("null"),
    ),
    compare: df.select(
      x.eq(y),
      x.eqMissing(y).alias("same"),
      x.isIn([0, 2, null]).alias("in"),
    ),
    math: df.select(
      x.mod(3),
      x.floorDiv(-3).alias("floor"),
      x.clip(-2, 4).alias("clip"),
    ),
    logic: df.select(
      flag.and(x.gt(1)),
      flag.or(y.lt(1)).alias("either"),
      flag.not().alias("inverse"),
    ),
    when: df.select(pl.when(flag).then(x).otherwise(y)),
    filter: df.filter(x.gt(0), y.isNotNull()).select("g", "x"),
    reductions: df.select(
      x.sum(),
      x.mean().alias("mean"),
      x.std().alias("std"),
      x.median().alias("median"),
      x.nUnique().alias("unique"),
      x.quantile(0.33, "linear").alias("q"),
      x.count().alias("count"),
      len(),
    ),
    fill: df.select(
      x.forwardFill(2),
      x.backwardFill().alias("back"),
      x.interpolate().alias("interpolated"),
    ),
    cum: df.select(
      x.cumSum(),
      x.cumMin().alias("min"),
      x.cumCount().alias("count"),
      x.cumMax(true).alias("max"),
    ),
    rolling: df.select(
      x.rollingSum(4, { minSamples: 2 }),
      x.rollingMean(3, { minSamples: 1, center: true }).alias("mean"),
      x.rollingMax(2).alias("max"),
    ),
    shift: df.select(
      x.shift(-2),
      x.diff().alias("diff"),
      x.shift(1, 0).alias("previous"),
    ),
    rank: df.select(
      x.rank(),
      x.rank("dense", { descending: true }).alias("dense"),
      x.rank("ordinal").alias("ordinal"),
    ),
    horizontal: df.select(
      pl.sumHorizontal("x", "y"),
      pl.meanHorizontal("x", "y").alias("avg"),
      pl.coalesce("x", "y", pl.lit(9)).alias("first"),
    ),
    sort: df.sort(["g", "x"], {
      descending: [false, true],
      nullsLast: [false, true],
    }),
    group: df
      .groupBy("g")
      .agg(
        x.sum(),
        y.mean(),
        x.filter(flag).sum().alias("subtotal"),
        x.alias("xs"),
        len(),
      ),
    groupKeys: df.groupBy("g", "flag").agg(x.first(), y.last(), len()),
    window: df.select(
      x.sum().over("g"),
      y.cumSum().over("g"),
      x.rank().over("g").alias("rank"),
    ),
    ordered: df.select(
      x.cumSum().over("g", { orderBy: "y" }),
      y.shift().over("g", { orderBy: "x" }),
    ),
    distinct: df.unique({ subset: ["g", "x"], keep: "last" }),
    dedup: df.select(x.isUnique(), x.isDuplicated().alias("dup")),
    lists: df.select(
      pl.concatList("x", "y").list.sum(),
      pl.concatList("y", "x").list.first(),
    ),
    nested: df.select(pl.struct("x", "y").alias("obj")).unnest("obj"),
    summary: df
      .lazy()
      .filter(x.isNotNull())
      .withColumns(x.mul(y).alias("total"))
      .groupBy("g")
      .agg(col("total").sum(), len())
      .sort("g")
      .collectSync(),
  };
}
function relational() {
  const left = new DataFrame({ id: [1, 2, 2, null], v: ["a", "b", "c", "d"] });
  const right = new DataFrame({ id: [2, 2, 3, null], v: ["x", "y", "z", "n"] });
  const out = {};
  for (const how of ["inner", "left", "right", "full", "semi", "anti"])
    for (const match of [false, true])
      out[how + "-" + Number(match)] = left.join(right, {
        on: "id",
        how,
        nullsEqual: match,
      });
  const events = new DataFrame({ t: [0, 1, 2, 3, 5, 6, 10, 11] });
  const rates = new DataFrame({ t: [1, 1, 3, 7, 10], rate: [1, 2, 3, 4, 5] });
  for (const strategy of ["backward", "forward", "nearest"])
    for (const exact of [false, true])
      out[strategy + "-" + Number(exact)] = events.joinAsOf(rates, {
        on: "t",
        strategy,
        allowExactMatches: exact,
        tolerance: 3,
      });
  for (const closed of ["left", "right", "none", "both"])
    out["dynamic-" + closed] = events
      .groupByDynamic("t", { every: "3i", period: "4i", closed })
      .agg(len());
  const other = new DataFrame({
    key: ["a", "b", "a", "b"],
    tag: ["x", "x", "y", "x"],
    v: [2, 1, 3, 4],
  });
  out.pivot = other.pivot({
    on: "tag",
    index: "key",
    values: "v",
    aggregateFunction: "sum",
  });
  out.unpivot = out.pivot.unpivot({ index: "key" });
  out.explode = new DataFrame({ v: [[1, null], [], [2], null] }).explode("v");
  const text = new DataFrame({
    s: [" New York ", "東京", "aabb", "🤗ß", null],
  });
  const s = col("s").str;
  out.text = text.select(
    s.lenChars(),
    s.lenBytes().alias("bytes"),
    s.stripChars().alias("clean"),
    s.slice(-2).alias("slice"),
    s.contains("a+").alias("a"),
  );
  return out;
}
function equal(a, b, path) {
  if (
    typeof a === "number" &&
    typeof b === "number" &&
    Math.abs(a - b) <= 1e-10 * Math.max(1, Math.abs(b))
  )
    return;
  if (Array.isArray(a) && Array.isArray(b)) {
    assert.equal(a.length, b.length, path + " length");
    for (let i = 0; i < a.length; i++) equal(a[i], b[i], path + "[" + i + "]");
  } else assert.deepEqual(a, b, path);
}
const folder = await mkdtemp(join(tmpdir(), "polars-reference-"));
try {
  const files = new DataFrame(
    {
      id: [9007199254740993n, -7n, null],
      x: [1, 2, 3],
      name: ["café", null, ""],
      items: [[1, null], [], null],
      when: [new Date("2024-02-29"), null, new Date("1969-12-31")],
    },
    { schema: { when: "Date" } },
  );
  await writeFile(join(folder, "ts.parquet"), pl.writeParquet(files));
  await writeFile(join(folder, "ts.ipc"), pl.writeIpc(files));
  const fixtures = [
    0,
    1,
    2,
    3,
    4,
    5,
    7,
    11,
    20,
    41,
    79,
    ...Array.from({ length: 32 }, () => random(90)),
  ].map(fixture);
  const expected = JSON.parse(
    execFileSync(
      process.env.PYTHON ?? "python3",
      ["reference/compare.py", folder],
      {
        input: JSON.stringify(fixtures),
        encoding: "utf8",
        maxBuffer: 64 * 1024 * 1024,
      },
    ),
  );
  let total = 0;
  const results = [...fixtures.map(cases), relational()];
  assert.equal(results.length, expected.cases.length);
  for (const [i, batch] of results.entries()) {
    assert.deepEqual(Object.keys(batch), Object.keys(expected.cases[i]));
    for (const [name, df] of Object.entries(batch)) {
      const target = expected.cases[i][name];
      const label = "fixture " + i + " " + name;
      assert.deepEqual(df.columns, target.columns, label);
      if (i < fixtures.length) {
        const describe = (t) =>
          typeof t === "string" ? t : "List(" + describe(t.inner) + ")";
        assert.deepEqual(df.dtypes.map(describe), target.types, label);
      }
      equal(df.rows(), target.rows, label);
      total++;
    }
  }
  const ipc = pl.readIpc(await readFile(join(folder, "py.ipc")));
  const parquet = await pl.readParquet(
    await readFile(join(folder, "py.parquet")),
  );
  for (const data of [ipc, parquet]) {
    assert.deepEqual(data.toObject(), files.toObject());
    assert.deepEqual(data.schema, files.schema);
  }
  console.log(
    total +
      " result comparisons match Python Polars " +
      expected.version +
      ". Parquet and Arrow IPC passed in both directions.",
  );
} finally {
  await rm(folder, { recursive: true, force: true });
}
