import { test } from "node:test";
import assert from "node:assert/strict";
import {
  DataFrame,
  LazyFrame,
  col,
  lit,
  len,
  collectAll,
  scanBatches,
  scanCsv,
  scanNdjson,
  concat,
  ColumnNotFoundError,
  SchemaError,
} from "polars-typescript";
const df = new DataFrame({
  key: ["c", "a", "b", "a", "a", "b", "c"],
  x: [3, 2, 5, null, 7, 1, 1],
  y: [1, 2, 3, 4, 5, 6, 7],
});
const source = () =>
  scanBatches(df.schema, function* () {
    yield df.head(3);
    yield df.slice(3, 2);
    yield df.tail(2);
  });
const queries = [
  (f) =>
    f
      .withColumns(col("x").fillNull(0).mul(2).alias("double"))
      .select("double", "key")
      .filter(col("double").gt(1))
      .slice(1, 3),
  (f) => f.filter(col("key").eq("z")).select(col("x").sum(), len()),
  (f) => f.select(col("x").sum(), col("y").mean(), len()),
  (f) => f.select("x", col("x").sum().alias("whole"), lit(3)),
  (f) => f.select(col("x").cumSum().over("key"), col("y").rollingMean(3)),
  (f) =>
    f
      .withColumns(col("x").fillNull(2))
      .groupBy("key")
      .agg(col("x").sum(), len())
      .sort("key"),
  (f) => f.select("x").tail(3).withRowIndex(),
  (f) =>
    f
      .select(col("x").alias("y"), col("y").alias("x"))
      .filter(col("y").lt(3))
      .select("x"),
  (f) => f.filter(col("x").gt(0)).slice(2, 3).slice(1, 1),
  (f) => f.withColumns(lit(4).alias("z")).select("z"),
  (f) =>
    f
      .withColumns(col("x").alias("y"))
      .select("y")
      .withColumns(col("y").add(1))
      .select("y"),
  (f) => f.head(0).select(col("x").sum(), len()),
  (f) => f.head(0).select("key", "x"),
  (f) => f.filter(col("x").gt(99)).select("key"),
  (f) => f.select(lit(7)),
  (f) => f.sort("x", { nullsLast: true }).unique({ subset: "key" }),
  (f) => f.filter(col("x").isNotNull()).select(col("y").diff()).dropNulls(),
  (f) => f.groupBy("key").agg(col("y").sortBy("x"), col("x").first()),
];
for (const [i, query] of queries.entries())
  test(
    "eager, lazy and optimized batches agree for pipeline " + (i + 1),
    async () => {
      const expected = query(df);
      const sync = query(df.lazy()).collectSync();
      assert.deepEqual(sync.toObject(), expected.toObject());
      for (const batchSize of [1, 2, 5, 100]) {
        for (const plan of [query(df.lazy()), query(source())]) {
          const result = await plan.collect({ batchSize });
          assert.deepEqual(result.schema, expected.schema);
          assert.deepEqual(result.toObject(), expected.toObject());
          const parts = await Array.fromAsync(
            plan.collectBatches({ batchSize }),
          );
          assert.ok(parts.every((batch) => batch.height <= batchSize));
          assert.deepEqual(concat(parts).toObject(), expected.toObject());
        }
      }
      assert.deepEqual(
        (await query(source()).collect({ optimized: false })).toObject(),
        expected.toObject(),
      );
    },
  );
test("filter and slice stop iteration, release the source and avoid unnecessary opens", async () => {
  let opened = 0,
    pulled = 0,
    closed = 0;
  const scan = scanBatches({ x: "Int32", extra: "String" }, async function* () {
    opened++;
    try {
      for (let i = 0; i < 100; i++) {
        pulled++;
        yield new DataFrame({ x: [i], extra: ["ignore"] });
      }
    } finally {
      closed++;
    }
  });
  const plan = scan.filter(col("x").gt(2)).select("x").limit(2);
  assert.equal(opened, 0);
  assert.match(plan.explain(), /PROJECT x/);
  assert.deepEqual(await plan.collectSchema(), { x: "Int32" });
  assert.equal(opened, 0);
  assert.deepEqual((await plan.collect()).toObject(), { x: [3, 4] });
  assert.deepEqual([opened, pulled, closed], [1, 5, 1]);
  assert.deepEqual((await scan.limit(0).collect()).schema, {
    x: "Int32",
    extra: "String",
  });
  assert.equal(opened, 1);
  const abort = AbortSignal.abort();
  await assert.rejects(scan.collect({ signal: abort }), { name: "AbortError" });
  assert.equal(opened, 1);
});
test("independent branches, asynchronous joins and empty input schemas", async () => {
  const lf = source();
  const [left, right] = await collectAll([lf.head(2), lf.tail(2)]);
  assert.deepEqual(left.toObject(), df.head(2).toObject());
  assert.deepEqual(right.toObject(), df.tail(2).toObject());
  const joined = await lf
    .join(lf.select("key").unique(), { on: "key", validate: "m:1" })
    .collect();
  assert.deepEqual(joined.toObject(), df.toObject());
  assert.throws(() => lf.collectSync(), /asynchronous/);
  const empty = scanBatches(df.schema, () => []);
  assert.deepEqual((await empty.select("x").collect()).schema, { x: "Int32" });
  assert.deepEqual((await empty.select(len()).collect()).rows(), [[0]]);
  await assert.rejects(empty.select("missing").collect(), ColumnNotFoundError);
  await assert.rejects(
    scanBatches({ x: "String" }, () => [df.select("x")]).collect(),
    SchemaError,
  );
});
test("text scan work is deferred and reusable", async () => {
  const invalid = scanCsv("x,y\n1");
  assert.throws(() => invalid.collectSync(), /fields/);
  assert.deepEqual(
    scanNdjson('{"x":2}\n{"x":4}').select(col("x").mean()).collectSync().rows(),
    [[3]],
  );
  const query = new LazyFrame({ x: [1, 2] }).select(col("x").add(1));
  assert.deepEqual((await query.collect()).rows(), [[2], [3]]);
  const empty = scanCsv("x,y\n");
  assert.deepEqual((await empty.collect({ batchSize: 1 })).columns, ["x", "y"]);
});
test("overwriting an early column preserves its position through projection pruning", async () => {
  const query = df.lazy().withColumns(lit("a").alias("key"));
  assert.deepEqual((await query.collect()).columns, df.columns);
  assert.deepEqual((await query.collect()).rows(), query.collectSync().rows());
  assert.deepEqual((await query.head(0).collect()).columns, df.columns);
});
test("schema resolution joins asynchronous plans without consuming batches or calling user transforms", async () => {
  let reads = 0;
  const lf = scanBatches(df.schema, function* () {
    reads++;
    yield df;
  });
  const right = lf.select("key", col("x").alias("amount"));
  assert.deepEqual(await lf.join(right, { on: "key" }).collectSchema(), {
    ...df.schema,
    amount: "Int32",
  });
  assert.deepEqual(
    await lf
      .select(
        lit(1).mapElements(() => {
          throw new Error("evaluated");
        }, "String"),
      )
      .collectSchema(),
    { literal: "String" },
  );
  assert.equal(reads, 0);
  const left = df.lazy().join(right, { on: "key" });
  assert.deepEqual(
    (await left.collect()).rows(),
    df.join(df.select("key", col("x").alias("amount")), { on: "key" }).rows(),
  );
});
test("streaming reductions match eager null and numeric semantics across partitions", async () => {
  const df = new DataFrame({
    k: ["a", "a", "b", "b", null, "c", "a"],
    n: [null, 4, 0, 1, -2, null, 5],
    b: [true, null, false, true, null, null, true],
    big: [4n, 5n, 6n, 7n, 8n, null, 10n],
  });
  const lf = scanBatches(df.schema, function* () {
    for (let i = 0; i < df.height; i++) yield df.slice(i, 1);
  });
  const n = col("n"),
    b = col("b");
  const expressions = [
    n.sum(),
    n.mean().alias("mean"),
    n.product().alias("prod"),
    n.std().alias("std"),
    n.var(0).alias("var"),
    n.first().alias("first"),
    n.last().alias("last"),
    n.min().alias("min"),
    n.max().alias("max"),
    n.argMin().alias("argMin"),
    n.argMax().alias("argMax"),
    n.count().alias("count"),
    n.nullCount().alias("nulls"),
    b.all(false).alias("all"),
    b.any(false).alias("any"),
    b.sum(),
    col("big").sum(),
    len(),
  ];
  for (const q of [
    (f) => f.groupBy("k").agg(expressions),
    (f) => f.select(expressions),
    (f) => f.filter(n.gt(20)).select(expressions),
    (f) => f.filter(n.gt(20)).groupBy("k").agg(expressions),
  ]) {
    const plan = q(lf);
    assert.match(plan.explain(), /streaming aggregate/);
    const result = await plan.collect();
    assert.deepEqual(result.schema, q(df).schema);
    assert.deepEqual(result.rows(), q(df).rows());
  }
  assert.doesNotMatch(
    lf.groupBy("k").agg(n.median()).explain(),
    /streaming aggregate/,
  );
  assert.match(lf.groupBy("k").agg(n.sum()).explain(), /PROJECT k, n/);
});
