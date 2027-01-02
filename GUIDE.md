# DataFrame recipes

[Project overview](README.md) · [Quick start](README.md#quick-start) · [Features](FEATURES.md)

[Development](#development-and-verification)

## Build an expression

An expression describes how to produce a column. Reuse it in a projection, a filter, or a grouped calculation. Here the filter uses the original unit and price columns.

```js
import { DataFrame, col, len } from "polars-typescript";

const lines = new DataFrame({
  sku: ["tea", "tea", "coffee"],
  units: [2, 3, 4],
  price: [5, 5, 8],
});
const revenue = col("units").mul(col("price"));

const totals = lines
  .filter(revenue.ge(10))
  .groupBy("sku")
  .agg(len().alias("lines"), revenue.sum().alias("revenue"))
  .sort("revenue", { descending: true });

console.log(totals.toRecords());
// [{ sku: "coffee", lines: 1, revenue: 32 }, { sku: "tea", lines: 2, revenue: 25 }]
```

Use another `withColumns` call when an expression needs a column created by the previous call. A single call evaluates its expressions against the input frame.

## Keep identifiers exact

Use `bigint` for 64-bit integers. A schema also lets you keep a text identifier such as `"0012"` intact and preserve column types in an empty result.

```js
import { readCsv, col } from "polars-typescript";

const data = readCsv(
  "account,order,units\n0012,9007199254740993,2\n0013,4,\n",
  {
    schema: { account: "String", order: "Int64", units: "Int32" },
  },
);

console.log(data.item(0, "order")); // 9007199254740993n
console.log(data.select(col("units").count()).item()); // 1
console.log(data.filter(col("units").gt(5)).schema);
// { account: "String", order: "Int64", units: "Int32" }
```

CSV uses a bare empty field for null and two quotes for an empty string. Choose `nullValues` to recognize additional markers. ISO dates can be read with `tryParseDates: true` or an explicit `Date` or `Datetime` schema.

## Calculate a moving average

The [readings example](examples/readings.mjs) keeps each sensor's measurements together inside a window. `orderBy` orders the calculation within a sensor. The result maps back to the original row positions.

```js
import { DataFrame, col } from "polars-typescript";

const readings = new DataFrame({
  sensor: ["north", "south", "north", "south", "north"],
  at: [1, 1, 2, 2, 3],
  value: [11, 8, 15, 10, 13],
});
const average = col("value")
  .rollingMean(2, { minSamples: 1 })
  .over("sensor", { orderBy: "at" })
  .alias("average");

console.log(readings.select(average).toObject());
// { average: [11, 8, 13, 9, 14] }
```

For one row per time bucket, sort by the time column inside each sensor and use `groupByDynamic("at", { every: "2i", groupBy: "sensor" })`. For a datetime column, `every: "2h"` starts a new window every two hours.

## Match a price at the time of an order

A backward as-of join chooses the latest price at or before each order. Keep both inputs sorted by time within each SKU. The tolerance is measured in the same units as the integer time key.

```js
import { DataFrame } from "polars-typescript";

const orders = new DataFrame({ sku: ["tea", "tea", "tea"], at: [2, 6, 12] });
const prices = new DataFrame({
  sku: ["tea", "tea"],
  at: [1, 5],
  price: [5, 6],
});
const priced = orders.joinAsOf(prices, {
  on: "at",
  by: "sku",
  strategy: "backward",
  tolerance: 3,
});
console.log(priced.getColumn("price").toArray()); // [5, 6, null]
```

## Scan a file

Core text readers take text or UTF-8 bytes. Use the Node entry point for filesystem paths. This example writes a local Parquet file, reads the plan, and saves a CSV report.

```js
import { DataFrame, col } from "polars-typescript";
import {
  scanParquetFile,
  writeParquetFile,
  writeCsvFile,
} from "polars-typescript/node";

const orders = new DataFrame({
  region: ["West", "East", "West"],
  revenue: [12, 25, 15],
  note: ["a", "b", "c"],
});
await writeParquetFile("sales.parquet", orders);
const report = scanParquetFile("sales.parquet")
  .filter(col("revenue").ge(15))
  .groupBy("region")
  .agg(col("revenue").sum())
  .sort("region");

console.log(await report.explainAsync());
await writeCsvFile("totals.csv", report);
```

The reader projects `region` and `revenue`. It can use the filter to skip Parquet data pages. Each local file writer stages output beside its destination and renames the completed file into place. A failed run preserves the previous file.

## Read partitioned Parquet

Give `scanParquet` or `readParquet` an ordered array of files or a function that opens a fresh listing. Each entry can be a byte view, an `ArrayBuffer`, or a range reader with `size` and `read(offset, length, signal)`. The same plan can run several times.

```js
import { DataFrame, scanParquet, col } from "polars-typescript";

const files = [
  new DataFrame({ id: [1n, 2n], units: [4, 7] }).writeParquet(),
  new DataFrame({ id: [3n, 4n], units: [9, 1] }).writeParquet(),
];
const orders = scanParquet(async function* ({ signal }) {
  for (const file of files) {
    signal?.throwIfAborted();
    yield file;
  }
});

const report = orders.filter(col("units").gt(5)).select("id").head(2);
console.log((await report.collect()).rows()); // [[2n], [3n]]
```

With a SeaweedFS filer, use `scanParquet(filer.rangeSource("/sales", { suffix: ".parquet" }))` to refresh the directory for each action. To replay pinned file versions, pass `filer.rangeSource(references)` with the ordered results of `await filer.reference(path)`.

The first file supplies the schema for the listing. For nullable fields, declare the type across partitions, for example `new DataFrame({ note: [null] }, { schema: { note: "String" } })`. This keeps the same column type in files containing only nulls. A zero-row file works for an empty partition. Every visited file must have the same column names and types, in any top-level order. Set `columns` on the scan to check a common subset. The source `filter` runs before its `limit`, which counts matching rows across all files. Lazy operations run on that result. Each action closes the listing when it finishes, reaches the requested rows, or is cancelled. A generator can release its own resources in `finally`.

## Stream a grouped report

Use a fresh iterable for each collection. A source with a declared schema can return zero batches and still produce typed output. The query below retains one sum and one count per region.

```js
import { DataFrame, col, len, scanBatches } from "polars-typescript";

const source = scanBatches(
  { region: "String", units: "Int32" },
  async function* (signal) {
    signal?.throwIfAborted();
    yield new DataFrame({ region: ["West", "East"], units: [3, 5] });
    yield new DataFrame({ region: ["West", "West"], units: [2, 1] });
  },
);

const report = source
  .groupBy("region")
  .agg(col("units").sum(), len().alias("orders"));
for await (const batch of report.collectBatches({ batchSize: 1 })) {
  console.log(batch.row(0));
}
// { region: "West", units: 6, orders: 3 }
// { region: "East", units: 5, orders: 1 }
```

Use `AbortController.signal` in collection options for cancellation. `explain()` labels batch operations and streaming aggregates. Set `optimized: false` to compare against full materialization.

## Exchange columnar data

The core API accepts and returns `arrow-typescript` tables. IPC files and streams use the same reader. The Parquet reader accepts bytes or a range source with a byte length in `size` and an asynchronous `read(offset, length, signal)` method.

```js
import { DataFrame, readIpc, readParquet } from "polars-typescript";

const data = new DataFrame({
  id: [9007199254740993n, 2n],
  tags: [["tea", "sale"], []],
});
const ipc = data.writeIpc({ format: "stream" });
const restored = await readParquet(readIpc(ipc).writeParquet());
console.log(restored.equals(data, { checkDtype: true })); // true
```

### Scan Arrow batches

Use `scanArrow(table)` or `scanArrow(recordBatch)` to project and slice Arrow vectors before converting values. A factory opens a fresh iterator for each action. Both eager and lazy frames provide `intoArrowBatches()`, so a producer can pass its records directly to another query.

```js
import { DataFrame, scanArrow } from "polars-typescript";

const orders = new DataFrame(
  { id: [null, 9007199254740993n], units: [1, 2] },
  { schema: { id: "Int64", units: "Int32" } },
);
const ids = orders.lazy().select("id");
const query = scanArrow((options) => ids.intoArrowBatches(options));
const result = await query.limit(2).collect({ batchSize: 1 });
console.log(result.toObject().id); // [null, 9007199254740993n]
```

The same callback works with a Daft frame as the producer. To send a Polars query to `daft-typescript`, use its `fromArrow((options) => query.intoArrowBatches(options))`.

Pass `batchSize` and `signal` through to the producer. Each record carries the same schema. An empty result yields one zero-row record with its field types. The scan closes the iterator when a preview finishes or the consumer stops.

Use `writeIpcStream(query, { batchSize: 1024 })` for an async iterable of IPC bytes. For IPC files, `await scanIpc(bytes).select("id").limit(5).collect()` decodes the projected buffers from the records needed for the preview.

## Development and verification

Run these checks locally from the project root.

```sh
npm ci
npm test
npm run lint
npm run test:package
npm run bench
```

The package check installs the generated archive in a temporary application and verifies TypeScript declarations, example output, and local file exchange. The benchmark checks the report against an independent calculation. Pass a larger row count with `npm run bench -- 5000000`.

The optional comparison suite uses Python Polars 2.2.0 as a reference. It checks seeded datasets, individual relational operations, and both directions of Arrow IPC and Parquet exchange. The library and the regular test suite run entirely in JavaScript.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install polars
PYTHON=.venv/bin/python npm run test:parity
```

### Integer sums

Summing Int32 or UInt32 yields a Float64 column with JavaScript number values.
The reduction throws if an intermediate integer total exceeds the safe integer range.
Cast the input to Int64 or UInt64 before summing when larger totals are expected.
