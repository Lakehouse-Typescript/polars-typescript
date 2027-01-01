import assert from "node:assert/strict";
import test from "node:test";
import {
  RecordBatch,
  Table,
  schema,
  tableToIPC,
  readIPCStream,
} from "arrow-typescript";
import {
  DataFrame,
  SchemaError,
  col,
  intoArrowBatches,
  readIpc,
  scanArrow,
  scanIpc,
  writeIpcStream,
} from "polars-typescript";

const df = new DataFrame(
  {
    id: [null, 9007199254740993n, -9223372036854775808n],
    key: [null, 18446744073709551615n, 3n],
    day: [null, new Date(-86400000), new Date(0)],
    ts: [null, new Date(-1), new Date(1)],
    count: [null, 2, 3],
    label: [null, "東京", ""],
  },
  {
    schema: {
      id: "Int64",
      key: "UInt64",
      day: "Date",
      ts: "Datetime",
      count: "Int32",
      label: "String",
    },
  },
);
const data = df.toArrow();
const record = data.batches[0];

test("static Arrow scans project and slice before decoding any cells", async () => {
  const input = df.toArrow();
  const first = input.batches[0];
  first.getChild("label").get = () => assert.fail("unexpected cell access");
  first.getChild("label").slice = () => assert.fail("unexpected vector slice");
  first.getChild("key").get = () => assert.fail("expected a bounded view");
  const projected = scanArrow(input).select("key", "id").limit(2);
  assert.match(projected.explain(), /PROJECT id, key.*LIMIT 2/);
  assert.deepEqual(
    (await projected.collect()).toObject(),
    df.select("key", "id").head(2).toObject(),
  );
  assert.deepEqual(await projected.collectSchema(), {
    key: "UInt64",
    id: "Int64",
  });
  assert.deepEqual(scanArrow(data).collectSync().toObject(), df.toObject());
  assert.deepEqual(scanArrow(record).collectSync().toObject(), df.toObject());
  const rows = new RecordBatch(schema([]), [], 3);
  assert.equal((await scanArrow(rows).limit(2).collect()).height, 2);
});

test("lazy factories reopen for each action and release a paused producer immediately", async () => {
  let opens = 0,
    pulls = 0,
    closes = 0;
  const controller = new AbortController();
  const query = scanArrow(async function* ({ signal, batchSize }) {
    opens++;
    assert.ok(batchSize > 0);
    if (signal) assert.equal(signal, controller.signal);
    try {
      pulls++;
      yield record;
      pulls++;
      throw new Error("read ahead");
    } finally {
      closes++;
    }
  });
  assert.equal(opens, 0);
  assert.deepEqual(await query.collectSchema(), df.schema);
  assert.deepEqual([opens, pulls, closes], [1, 1, 1]);
  assert.deepEqual((await query.limit(0).collect()).schema, df.schema);
  assert.deepEqual(
    (await query.limit(1).collect()).toObject(),
    df.head(1).toObject(),
  );
  assert.deepEqual([opens, pulls, closes], [3, 3, 3]);
  const batches = query.intoArrowBatches({
    batchSize: 1,
    signal: controller.signal,
  });
  assert.equal((await batches.next()).value.numRows, 1);
  assert.deepEqual([opens, pulls, closes], [4, 4, 3]);
  controller.abort(new Error("stop preview"));
  await assert.rejects(batches.next(), /stop preview/);
  assert.deepEqual([opens, pulls, closes], [4, 4, 4]);
  for await (const chunk of writeIpcStream(query)) {
    assert.ok(chunk.length > 0);
    break;
  }
  assert.deepEqual([opens, pulls, closes], [5, 5, 5]);
});

test("callbacks retain row order through projections, filters and batches", async () => {
  const query = scanArrow(() => [record.slice(0, 1), record.slice(1)])
    .filter(col("count").gt(1))
    .select("key", "day", "ts", "id");
  const expected = df.slice(1).select("key", "day", "ts", "id");
  assert.deepEqual(
    (await query.collect({ batchSize: 1 })).toObject(),
    expected.toObject(),
  );
  assert.deepEqual(
    (await query.collect({ optimized: false })).schema,
    expected.schema,
  );
  const frames = await Array.fromAsync(
    query.intoArrowBatches({ batchSize: 1 }),
  );
  assert.deepEqual(
    frames.map((b) => b.numRows),
    [1, 1],
  );
  assert.deepEqual(
    frames.flatMap((b) => b.toArray()),
    expected.toArrow().toArray(),
  );
  assert.deepEqual(
    (
      await scanArrow((opts) => query.intoArrowBatches(opts)).collect()
    ).toObject(),
    expected.toObject(),
  );
});

test("typed empty and nullable batches round-trip through IPC and in-memory readers", async () => {
  const emptyTable = new Table(data.schema, []);
  for (const empty of [
    scanArrow(emptyTable),
    scanArrow(() => [record.slice(0, 0)]),
    scanArrow(data).limit(0),
  ]) {
    assert.deepEqual((await empty.collect()).schema, df.schema);
    const records = await Array.fromAsync(empty.intoArrowBatches());
    assert.deepEqual(
      records.map((b) => b.numRows),
      [0],
    );
    assert.deepEqual(records[0].schema, data.schema);
  }
  for (const input of [df, df.clear()]) {
    for (const frame of [input, input.lazy()]) {
      const options = {
        batchSize: 1,
        compression: "lz4",
        dictionaryColumns: ["label"],
      };
      const records = await Array.fromAsync(intoArrowBatches(frame, options));
      const chunks = await Array.fromAsync(writeIpcStream(frame, options));
      const streamed = await Array.fromAsync(readIPCStream(chunks));
      for (const batches of [records, streamed]) {
        assert.deepEqual(
          batches.map((b) => b.numRows),
          input.height ? [1, 1, 1] : [0],
        );
        for (const batch of batches)
          assert.deepEqual(batch.schema, data.schema);
      }
      const bytes = Buffer.concat(chunks);
      assert.deepEqual(readIpc(bytes).schema, input.schema);
      assert.deepEqual(
        (await scanIpc(bytes).collect()).toObject(),
        input.toObject(),
      );
    }
  }
});

test("IPC files decode only projected buffers and demanded records", async () => {
  const source = new DataFrame({
    id: [1n, 2n],
    payload: ["one", "x".repeat(5000)],
  }).toArrow();
  const first = source.batches[0].slice(0, 1);
  const second = source.batches[0].slice(1);
  const file = tableToIPC(new Table(source.schema, [first, second]), "file");
  const query = scanIpc(file, { maxDecodedBytes: 64 });
  assert.deepEqual((await query.limit(1).collect()).toObject(), {
    id: [1n],
    payload: ["one"],
  });
  assert.deepEqual((await query.select("id").collect()).toObject(), {
    id: [1n, 2n],
  });
  await assert.rejects(query.collect(), /limit|decoded|bytes/i);
});

test("schema drift rejects projected-away and empty fields and closes the factory", async () => {
  let closed = false;
  const bad = scanArrow(function* () {
    try {
      yield record;
      yield record.select(["id"]).slice(0, 0);
    } finally {
      closed = true;
    }
  });
  await assert.rejects(bad.select("id").collect(), SchemaError);
  assert.equal(closed, true);
  await assert.rejects(scanArrow(() => []).collect(), /zero-row record batch/);
  await assert.rejects(
    scanArrow(() => [record]).collect({ batchSize: 0 }),
    /batchSize/,
  );
});

test("list views and run-end encoded columns retain logical values through IPC", async (t) => {
  const arrow = await import("arrow-typescript");
  if (!arrow.runEndEncoded || !arrow.listView || !arrow.largeListView) {
    return t.skip("Requires Arrow vector layout support");
  }
  const values = {
    tags: [["a", "a", null], null, [], ["b"]],
    ids: [[1n, 2n], [], null, [9007199254740993n]],
    region: ["east", "east", null, "west"],
  };
  const table = arrow.tableFromArrays({
    tags: arrow.vectorFromArray(
      values.tags,
      arrow.listView(arrow.runEndEncoded("int16", "utf8")),
    ),
    ids: arrow.vectorFromArray(values.ids, arrow.largeListView("int64")),
    region: arrow.vectorFromArray(
      values.region,
      arrow.runEndEncoded("int32", "utf8"),
    ),
  });
  assert.deepEqual(scanArrow(table).collectSync().toObject(), values);
  for (const format of ["file", "stream"]) {
    const bytes = tableToIPC(table, format);
    assert.deepEqual(readIpc(bytes).toObject(), values);
    const result = await scanIpc(bytes)
      .select("region", "tags")
      .limit(3)
      .collect({ batchSize: 1 });
    assert.deepEqual(result.toObject(), {
      region: values.region.slice(0, 3),
      tags: values.tags.slice(0, 3),
    });
  }
});
