import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, rm, writeFile, readFile, readdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  DataFrame,
  readCsv,
  readJson,
  readNdjson,
  fromArrow,
  toArrow,
  readIpc,
  writeIpc,
  scanIpc,
  readParquet,
  writeParquet,
  scanParquet,
  writeParquetStream,
  scanBatches,
  col,
  len,
  ShapeError,
  ComputeError,
  DuplicateError,
  SchemaError,
} from "polars-typescript";
import * as files from "polars-typescript/node";
async function temp(t) {
  const dir = await mkdtemp(join(tmpdir(), "pl-ts-test-"));
  t.after(() => rm(dir, { recursive: true, force: true }));
  return dir;
}
test("CSV preserves quoted empty strings, Unicode, escaped quotes, CRLF and embedded newlines", () => {
  const text =
    '\uFEFFa,b,c\r\n1,"a, b",""\r\n2,"one\r\ntwo",\r\n3,"say ""hi""",東京\r\n';
  const df = readCsv(text);
  assert.deepEqual(df.toObject(), {
    a: [1, 2, 3],
    b: ["a, b", "one\r\ntwo", 'say "hi"'],
    c: ["", null, "東京"],
  });
  assert.deepEqual(
    df.writeCsv({ includeBom: true, lineTerminator: "\r\n" }),
    text,
  );
  assert.deepEqual(
    readCsv(new TextEncoder().encode(df.writeCsv())).toObject(),
    df.toObject(),
  );
  assert.deepEqual(
    readCsv("a;b\n1;yes\n;no", { separator: ";", columns: ["b", "a"] }).rows(),
    [
      ["yes", 1],
      ["no", null],
    ],
  );
  assert.deepEqual(
    readCsv("1,true\n2,false", {
      hasHeader: false,
      newColumns: ["id", "flag"],
    }).rows(),
    [
      [1, true],
      [2, false],
    ],
  );
  assert.deepEqual(readCsv("x\n9007199254740993\n-1").toObject(), {
    x: [9007199254740993n, -1n],
  });
  assert.deepEqual(
    readCsv("id,ts\n01,2024-03-22\nNA,2024-02-29", {
      tryParseDates: true,
      nullValues: "NA",
      schema: { id: "String" },
    }).row(0),
    { id: "01", ts: new Date("2024-03-22") },
  );
});
test("CSV rejects malformed records, invalid projections and duplicate names", () => {
  assert.throws(() => readCsv('x\n"bad'), ComputeError);
  assert.throws(() => readCsv('x\n"bad"x'), ComputeError);
  assert.throws(() => readCsv("x,y\n1"), ShapeError);
  assert.throws(() => readCsv("x,x\n1,2"), DuplicateError);
  assert.throws(() => readCsv("x\n1", { columns: "y" }), SchemaError);
  assert.deepEqual(readCsv("x\n1\ninvalid", { nRows: 1 }).toObject(), {
    x: [1],
  });
  assert.deepEqual(readCsv("x,y\n", { schema: { x: "Int64" } }).schema, {
    x: "Int64",
    y: "String",
  });
});
test("JSON readers preserve nested data and report bad lines, bigint JSON uses decimal strings", () => {
  const df = new DataFrame([
    { k: 1, obj: { x: "one" }, v: [1, null] },
    { k: 2, obj: null, v: [] },
  ]);
  assert.deepEqual(readJson(df.writeJson()).toObject(), df.toObject());
  assert.deepEqual(readNdjson(df.writeNdjson()).toObject(), df.toObject());
  assert.throws(() => readNdjson("{}\n\nwrong"), /line 3/);
  assert.throws(() => readJson("{}"), ShapeError);
  assert.equal(
    new DataFrame({ x: [9007199254740993n] }).writeNdjson(),
    '{"x":"9007199254740993"}\n',
  );
});
const typed = new DataFrame(
  {
    id: [-1n, 9007199254740993n, 3n],
    x: [1, 2, 3],
    f: [1.5, NaN, null],
    str: [null, "café", ""],
    flag: [true, false, null],
    raw: [new Uint8Array([255]), null, new Uint8Array()],
    d: [new Date(-86400000), new Date(0), null],
    ts: [new Date(-1), new Date(3456789), null],
    list: [[2, null], [], null],
    obj: [{ name: "a" }, { name: null }, null],
  },
  { schema: { d: "Date" } },
);
test("Arrow and both IPC formats preserve schema, binary, timestamps, nested and exact integer columns", () => {
  assert.deepEqual(fromArrow(toArrow(typed)).toObject(), typed.toObject());
  for (const format of ["stream", "file"]) {
    const bytes = writeIpc(typed, { format });
    assert.deepEqual(readIpc(bytes).toObject(), typed.toObject());
    assert.deepEqual(readIpc(bytes).schema, typed.schema);
    assert.deepEqual(
      scanIpc(bytes, { columns: ["x"] })
        .collectSync()
        .toObject(),
      { x: [1, 2, 3] },
    );
    assert.deepEqual(
      readIpc(writeIpc(typed.clear(), { format })).schema,
      typed.schema,
    );
  }
});
test("Parquet scans retain metadata for empty results and push supported predicates into range reads", async () => {
  const bytes = writeParquet(typed, { compression: "snappy" });
  const restored = await readParquet(bytes);
  assert.deepEqual(restored.toObject(), typed.toObject());
  assert.deepEqual(restored.schema, typed.schema);
  assert.deepEqual(
    (await readParquet(writeParquet(typed.clear()))).schema,
    typed.schema,
  );
  let reads = 0;
  const lazy = scanParquet({
    size: bytes.length,
    async read(offset, length) {
      reads++;
      return bytes.slice(offset, offset + length);
    },
  });
  assert.equal(reads, 0);
  assert.deepEqual(await lazy.collectSchema(), typed.schema);
  assert.ok(reads > 0);
  assert.deepEqual(
    (
      await lazy.filter(col("x").gt(1)).select("id").collect({ batchSize: 1 })
    ).toObject(),
    { id: [9007199254740993n, 3n] },
  );
  assert.deepEqual(
    (await lazy.filter(col("x").gt(10)).select("id").collect()).schema,
    { id: "Int64" },
  );
  assert.deepEqual(
    (await lazy.filter(col("str").isNull()).select("x").collect()).rows(),
    [[1]],
  );
  assert.deepEqual((await lazy.select("x").slice(1, 1).collect()).rows(), [
    [2],
  ]);
  assert.deepEqual((await lazy.select(len()).collect()).rows(), [[3]]);
  assert.deepEqual(
    (await scanParquet(bytes, { limit: 1 }).filter(col("x").gt(1)).collect())
      .shape,
    [0, typed.width],
  );
  assert.deepEqual(
    (await readParquet(bytes, { columns: ["str", "x"] })).columns,
    ["str", "x"],
  );
  await assert.rejects(
    readParquet(bytes, { columns: ["missing"] }),
    SchemaError,
  );
});
test("streamed Parquet encoding closes after early termination and preserves rows", async () => {
  const chunks = await Array.fromAsync(
    writeParquetStream(typed.lazy(), { batchSize: 1 }),
  );
  const data = await readParquet(Buffer.concat(chunks));
  assert.deepEqual(data.toObject(), typed.toObject());
  let closed = false;
  const input = scanBatches({ a: "Int32" }, function* () {
    try {
      for (let i = 0; i < 50; i++) yield new DataFrame({ a: [i] });
    } finally {
      closed = true;
    }
  });
  for await (const part of writeParquetStream(input, { batchSize: 1 })) {
    assert.ok(part.length);
    break;
  }
  assert.equal(closed, true);
});
test("Node file adapters replay each query and handle multiline CSV crossing a stream chunk", async (t) => {
  const dir = await temp(t);
  const df = new DataFrame({
    x: [1, 2, 3, 4],
    s: ["a".repeat(65524) + '"\r\nend', "東京", "", null],
  });
  for (const type of ["Csv", "Ndjson", "Parquet"]) {
    const path = join(dir, type);
    await files["write" + type + "File"](path, df.lazy(), { batchSize: 1 });
    const query = files["scan" + type + "File"](
      path,
      type === "Csv" ? { inferSchemaLength: 1 } : {},
    );
    assert.deepEqual(
      (await query.collect({ batchSize: 1 })).toObject(),
      df.toObject(),
    );
    assert.deepEqual(
      (
        await query.filter(col("x").gt(1)).select("s").head(2).collect()
      ).toObject(),
      { s: ["東京", ""] },
    );
    assert.deepEqual(
      (await files["read" + type + "File"](path)).toObject(),
      df.toObject(),
    );
  }
});
test("file writers keep the previous file on a partial write", async (t) => {
  const dir = await temp(t),
    path = join(dir, "data");
  await writeFile(path, "old contents");
  const broken = scanBatches({ x: "Int32" }, function* () {
    yield new DataFrame({ x: [1] });
    throw new Error("intentional failure");
  });
  await assert.rejects(files.writeCsvFile(path, broken), /intentional failure/);
  assert.equal(await readFile(path, "utf8"), "old contents");
  assert.deepEqual(await readdir(dir), ["data"]);
});
test("JSON integer tokens retain all 64 bits during parsing", () => {
  const input = '{"id":9007199254740993,"nested":[9223372036854775807]}';
  assert.deepEqual(readJson("[" + input + "]").row(0), {
    id: 9007199254740993n,
    nested: [9223372036854775807n],
  });
  assert.deepEqual(
    readNdjson(input + '\n{"id":1}')
      .getColumn("id")
      .toArray(),
    [9007199254740993n, 1n],
  );
  assert.equal(
    readJson('[{"id":18446744073709551615}]').item(),
    18446744073709551615n,
  );
});
test("NDJSON files use a stable schema, read incrementally and stop before malformed trailing rows", async (t) => {
  const dir = await temp(t),
    file = join(dir, "events.ndjson");
  await writeFile(
    file,
    '{"id":1,"x":null}\n\n{"id":2,"x":3}\n{"id":3,"x":4}\ninvalid\n',
  );
  const query = files.scanNdjsonFile(file, {
    schema: { x: "Int32" },
    inferSchemaLength: 1,
  });
  assert.deepEqual(await query.collectSchema(), { x: "Int32", id: "Int32" });
  assert.deepEqual(
    (await query.limit(3).collect({ batchSize: 1 })).toObject(),
    { x: [null, 3, 4], id: [1, 2, 3] },
  );
  await assert.rejects(query.collect(), /line 5/);
  await writeFile(file, '{"a":1}\n{"a":2,"b":3}\n');
  await assert.rejects(
    files.readNdjsonFile(file, { inferSchemaLength: 1 }),
    /after schema inference/,
  );
  assert.deepEqual(
    (await files.readNdjsonFile(file, { inferSchemaLength: null })).toObject(),
    { a: [1, 2], b: [null, 3] },
  );
  await writeFile(file, "");
  assert.deepEqual(
    (await files.readNdjsonFile(file, { schema: { a: "String" } })).schema,
    { a: "String" },
  );
});
test("CSV files honor projected fields, headerless batches and schema inference", async (t) => {
  const dir = await temp(t),
    file = join(dir, "items.csv");
  await writeFile(file, "ignored\n01,1\n02,2\n03,3\n04,broken\n");
  const query = files.scanCsvFile(file, {
    hasHeader: false,
    skipRows: 1,
    newColumns: ["id", "qty"],
    schema: { id: "String" },
    inferSchemaLength: 1,
  });
  assert.deepEqual((await query.limit(3).collect({ batchSize: 1 })).rows(), [
    ["01", 1],
    ["02", 2],
    ["03", 3],
  ]);
  assert.deepEqual((await query.head(0).collect()).schema, {
    id: "String",
    qty: "Int32",
  });
  await assert.rejects(query.collect(), ComputeError);
  assert.deepEqual(
    (
      await files.readCsvFile(file, {
        hasHeader: false,
        skipRows: 1,
        newColumns: ["id", "qty"],
        columns: ["id"],
        inferSchemaLength: 0,
      })
    ).toObject(),
    { id: ["01", "02", "03", "04"] },
  );
});
test("Parquet explain shows actual physical read choices after inspecting metadata", async () => {
  const plan = scanParquet(typed.writeParquet())
    .filter(col("x").gt(0))
    .select(col("id").sum());
  const detail = await plan.explainAsync();
  assert.match(detail, /PROJECT id, x/);
  assert.match(detail, /PREDICATE gt/);
  assert.match(detail, /streaming aggregate/);
  assert.doesNotMatch(
    await plan.explainAsync({ optimized: false }),
    /PREDICATE/,
  );
});
