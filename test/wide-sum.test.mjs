import { test } from "node:test";
import assert from "node:assert/strict";
import { col, readCsv } from "polars-typescript";
import { addNumber } from "../dist/expr/stats.js";

test("32-bit sums retain wide values through grouping, windows and CSV", async () => {
  const df = readCsv("region,amount\nA,2000000000\nA,1\nA,2000000000\n");
  assert.equal(df.schema.amount, "Int32");
  const sum = col("amount").sum();
  const grouped = await df.lazy().groupBy("region").agg(sum).collect();
  assert.equal(grouped.schema.amount, "Float64");
  assert.equal(grouped.writeCsv().trim(), "region,amount\nA,4000000001");
  assert.deepEqual(df.select(sum).rows(), [[4000000001]]);
  assert.deepEqual(
    df.select(col("amount").cumSum()).rows().at(-1),
    [4000000001],
  );
  assert.deepEqual(
    df.select(col("amount").rollingSum(3)).rows().at(-1),
    [4000000001],
  );
  assert.deepEqual(df.select(col("amount").cast("UInt32").sum()).rows(), [
    [4000000001],
  ]);
  assert.throws(
    () => addNumber(Number.MAX_SAFE_INTEGER, 1, "UInt32"),
    RangeError,
  );
  assert.throws(
    () => addNumber(Number.MIN_SAFE_INTEGER, -1, "Int32"),
    RangeError,
  );
});

test("negative and unsigned sums cross both 32-bit boundaries", async () => {
  const df = readCsv(
    "x,y\n-2000000000,2000000000\n-2000000000,2000000000\n-1,2000000000\n",
  );
  const sums = [col("x").sum(), col("y").cast("UInt32").sum()];
  assert.deepEqual(df.select(...sums).rows(), [[-4000000001, 6000000000]]);
  assert.deepEqual(
    (
      await df
        .lazy()
        .select(...sums)
        .collect()
    ).rows(),
    [[-4000000001, 6000000000]],
  );
});
