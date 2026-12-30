import { test } from "node:test";
import { writeParquet as encode, readParquetLayout } from "parquet-typescript";
import assert from "node:assert/strict";
import {
  DataFrame,
  InvalidOperationError,
  writeParquetStream,
  SchemaError,
  col,
  len,
  readParquet,
  scanParquet,
} from "polars-typescript";

const base = 9007199254740993n;
const first = new DataFrame({
  id: [base, base + 1n],
  amount: [1, 2],
  text: ["東京", null],
});
const second = new DataFrame({
  amount: [3, 4],
  text: ["São Paulo", "Berlin"],
  id: [base + 2n, base + 3n],
});
const a = first.writeParquet();
const b = second.writeParquet();
const empty = first.clear().writeParquet();

function tracked(bytes, reads = []) {
  return {
    size: bytes.byteLength,
    async read(offset, length, signal) {
      signal?.throwIfAborted();
      reads.push([offset, length]);
      return bytes.slice(offset, offset + length);
    },
  };
}

test("a fresh lazy listing opens only the partitions needed by each action", async () => {
  let opens = 0,
    closed = 0,
    visits = 0;
  const plan = scanParquet(async function* () {
    opens++;
    try {
      visits++;
      yield tracked(a);
      visits++;
      yield tracked(b);
      assert.fail("requested a partition after the limit");
    } finally {
      closed++;
    }
  })
    .select("id")
    .slice(1, 2);
  assert.equal(opens, 0);
  assert.deepEqual(await plan.collectSchema(), { id: "Int64" });
  assert.match(await plan.explainAsync(), /PROJECT id .*LIMIT 3/);
  assert.deepEqual([opens, visits, closed], [2, 2, 2]);
  const results = await Promise.all([
    plan.collect({ batchSize: 1 }),
    plan.collect(),
  ]);
  for (const df of results)
    assert.deepEqual(df.rows(), [[base + 1n], [base + 2n]]);
  assert.deepEqual([opens, visits, closed], [4, 6, 4]);
  await plan.collectBatches({ batchSize: 1 }).return();
  assert.equal(opens, 4);
});

test("arrays mix byte views, ArrayBuffers and range readers in file order", async () => {
  const padded = Buffer.concat([Buffer.of(0), a, Buffer.of(42)]);
  const inputs = [
    empty,
    padded.subarray(1, -1),
    tracked(empty),
    Uint8Array.from(b).buffer,
  ];
  const rows = [
    [base, 1, "東京"],
    [base + 1n, 2, null],
    [base + 2n, 3, "São Paulo"],
    [base + 3n, 4, "Berlin"],
  ];
  const plan = scanParquet(inputs);
  assert.deepEqual((await plan.collect()).rows(), rows);
  assert.deepEqual((await plan.collect({ optimized: false })).rows(), rows);
  assert.deepEqual(
    (
      await plan
        .select(col("amount").sum(), len().alias("n"))
        .collect({ batchSize: 1 })
    ).rows(),
    [[10, 4]],
  );
  assert.deepEqual((await readParquet([empty, empty])).schema, first.schema);
  assert.deepEqual(
    (await plan.filter(col("amount").gt(100)).collect()).schema,
    first.schema,
  );
  assert.deepEqual(
    (await readParquet(inputs, { limit: 0n })).schema,
    first.schema,
  );
  assert.deepEqual(
    (await readParquet(inputs, { limit: (1n << 63n) - 1n })).rows(),
    rows,
  );
  await assert.rejects(readParquet([]), SchemaError);
  for (const limit of [-1, 1.5, 2 ** 53, -1n, 1n << 63n])
    await assert.rejects(readParquet(inputs, { limit }), RangeError);
});

test("the source filter precedes a global limit and lazy filters follow it", async () => {
  const source = async function* () {
    yield a;
    yield empty;
    yield b;
    assert.fail("unexpected file past the global limit");
  };
  const options = {
    columns: ["id"],
    filter: { column: "amount", op: "gt", value: 1 },
    limit: 2n,
  };
  assert.deepEqual((await readParquet(source, options)).rows(), [
    [base + 1n],
    [base + 2n],
  ]);
  const plan = scanParquet(source, options).filter(col("id").gt(base + 1n));
  for (const optimized of [true, false])
    assert.deepEqual((await plan.collect({ optimized, batchSize: 1 })).rows(), [
      [base + 2n],
    ]);
  assert.deepEqual(
    (
      await scanParquet(source)
        .filter(col("amount").gt(1))
        .select("id")
        .head(2)
        .collect()
    ).rows(),
    [[base + 1n], [base + 2n]],
  );
});

test("filtered range scans share metadata reads within one action and skip payload pages", async () => {
  const bytes = new DataFrame({
    id: [base, base + 1n],
    amount: [1, 2],
    text: ["x".repeat(64000), "y".repeat(64000)],
  }).writeParquet({ compression: "uncompressed" });
  const reads = [];
  const plan = scanParquet([tracked(bytes, reads)])
    .filter(col("amount").gt(1))
    .select("id");
  for (let pass = 0; pass < 2; pass++) {
    reads.length = 0;
    assert.deepEqual((await plan.collect()).rows(), [[base + 1n]]);
    assert.equal(
      new Set(reads.map(([o, n]) => o + "+" + n)).size,
      reads.length,
    );
    assert.equal(reads.filter(([offset]) => offset === 0).length, 1);
    assert.ok(reads.reduce((sum, [, n]) => sum + n, 0) < bytes.length / 8);
  }
});

test("a later schema is checked even with zero rows and the same projection", async () => {
  const changed = new DataFrame({ id: [1], amount: [2], text: ["new"] })
    .clear()
    .writeParquet();
  await assert.rejects(
    scanParquet([a, changed]).select("amount").collect(),
    /file 2 differs at column "id"/,
  );
  assert.deepEqual(
    (await readParquet([a, changed], { columns: ["amount"] })).rows(),
    [[1], [2]],
  );
  await assert.rejects(
    readParquet([a, first.select("id").writeParquet()]),
    SchemaError,
  );
  const other = new DataFrame({ id: [base], amount: [2], region: ["East"] });
  await assert.rejects(readParquet([a, other.writeParquet()]), SchemaError);
  const nested = (value) => new DataFrame({ items: [[value]] }).writeParquet();
  await assert.rejects(readParquet([nested(1), nested("1")]), SchemaError);
});

test("planning, downstream failures and early consumption release the current listing", async () => {
  let closed = 0;
  function listing(...inputs) {
    return async function* () {
      try {
        yield* inputs;
      } finally {
        closed++;
      }
    };
  }
  await assert.rejects(scanParquet(listing(Uint8Array.of(0))).collectSchema());
  await assert.rejects(scanParquet(listing(a)).select("unknown").collect());
  await assert.rejects(scanParquet(listing(a, Uint8Array.of(0))).collect());
  const iter = scanParquet(listing(a, b)).collectBatches({ batchSize: 1 });
  assert.deepEqual((await iter.next()).value.rows(), [[base, 1, "東京"]]);
  await iter.return();
  await scanParquet(listing(a, b)).head(0).collect();
  assert.equal(closed, 5);
});

test("scan and collection signals both cancel a listing and its range reads", async () => {
  for (const abortSource of [true, false]) {
    const scan = new AbortController(),
      collect = new AbortController();
    const cancel = abortSource ? scan : collect;
    let closed = 0,
      started = 0;
    const plan = scanParquet(
      async function* ({ signal }) {
        started++;
        try {
          const file = tracked(a);
          yield {
            size: file.size,
            async read(offset, length, active) {
              cancel.abort(new Error("stop reading"));
              assert.ok(signal.aborted);
              assert.ok(active.aborted);
              return file.read(offset, length, active);
            },
          };
        } finally {
          closed++;
        }
      },
      { signal: scan.signal },
    );
    await assert.rejects(
      plan.collect({ signal: collect.signal }),
      /stop reading/,
    );
    await assert.rejects(
      plan.collect({ signal: collect.signal }),
      /stop reading/,
    );
    assert.deepEqual([started, closed], [1, 1]);
  }
});

test("all-null fields retain their names or request a concrete type before writing", async () => {
  const df = new DataFrame({ id: [1], note: [null] });
  const typed = new DataFrame(
    { id: [2], note: [null] },
    { schema: { note: "String" } },
  );
  const later = new DataFrame({ id: [3], note: ["ok"] });
  const data = await readParquet([typed.writeParquet(), later.writeParquet()]);
  assert.deepEqual(data.rows(), [
    [2, null],
    [3, "ok"],
  ]);
  assert.deepEqual(data.schema, typed.schema);
  const probe = encode(
    [
      { name: "id", type: "int" },
      { name: "note", type: "unknown" },
    ],
    [{ id: 1, note: null }],
  );
  const supportsNull =
    (await readParquetLayout(probe)).tree.children.length === 2;
  for (const frame of [
    df,
    new DataFrame({ id: [1], nested: [{ inner: null }] }),
  ]) {
    if (supportsNull) {
      for (const bytes of [
        frame.writeParquet(),
        Buffer.concat(await Array.fromAsync(writeParquetStream(frame))),
      ]) {
        const result = await readParquet(bytes);
        assert.deepEqual(result.schema, frame.schema);
        assert.deepEqual(result.rows(), frame.rows());
      }
    } else {
      assert.throws(() => frame.writeParquet(), InvalidOperationError);
      await assert.rejects(
        writeParquetStream(frame).next(),
        /explicit type for all-null/,
      );
    }
  }
});

test("unfiltered reads reuse overlapping header and footer windows", async () => {
  for (const length of [10, 50000]) {
    const bytes = new DataFrame({
      id: [3n, 4n, 5n],
      text: ["one", "two", "x".repeat(length)],
    }).writeParquet({ compression: "uncompressed" });
    const reads = [];
    const result = await scanParquet(tracked(bytes, reads))
      .select("id")
      .collect();
    assert.deepEqual(result.rows(), [[3n], [4n], [5n]]);
    reads.sort(([a], [b]) => a - b);
    for (let i = 1; i < reads.length; i++)
      assert.ok(
        reads[i - 1][0] + reads[i - 1][1] <= reads[i][0],
        "range read twice",
      );
  }
});

test("a truncated gap in a metadata window fails before rows can escape", async () => {
  const source = tracked(a);
  const short = {
    size: source.size,
    async read(offset, length, signal) {
      const bytes = await source.read(offset, length, signal);
      return offset === 4 ? bytes.subarray(1) : bytes;
    },
  };
  await assert.rejects(
    readParquet(short),
    /range|length|truncated|expected|invalid/i,
  );
});
