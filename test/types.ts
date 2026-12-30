import {
  DataFrame,
  Series,
  LazyFrame,
  col,
  lit,
  when,
  len,
  selectors,
  List,
  Struct,
  types,
  scanBatches,
  readCsv,
  readParquet,
  scanParquet,
  writeParquet,
  readIpc,
  scanArrow,
  writeIpcStream,
  intoArrowBatches,
  type ArrowBatchSource,
  writeIpc,
  type Value,
  type Schema,
  type Expr,
  type Row,
  type ParquetSource,
  type ParquetSourceFactory,
  type RangeFile,
  type DataType,
} from "../src/index.js";
import { scanCsvFile, writeParquetFile } from "../src/node.js";

const schema: Schema = {
  id: types.Int64,
  items: List("String"),
  nested: Struct({ active: "Boolean" }),
};
const df: DataFrame = new DataFrame(
  [{ id: 1n, items: ["one"], nested: { active: true } }],
  { schema },
);
const series: Series = new Series(
  "counts",
  new Uint32Array([1, 2, 3]),
  "UInt32",
);
const label: Expr = when(col("id").gt(0n))
  .then("ready")
  .otherwise("missing")
  .alias("label");
const query: LazyFrame = df
  .lazy()
  .withColumns(label)
  .groupBy("label")
  .agg(len(), selectors.numeric().sum());
const item: Value = df.item(0, "id");
const row: Row = df.row(0);
const dtype: DataType = series.dtype;
const result: Promise<DataFrame> = query.collect();
const csv: DataFrame = readCsv("a,b\n1,b");
const nested: DataFrame = df.select(
  col("nested").struct.field("active"),
  col("items").list.first(),
);
const files: Promise<void> = writeParquetFile(
  "result.parquet",
  scanCsvFile("in.csv").select("amount"),
);
const scan: LazyFrame = scanBatches(schema, function* () {
  yield df;
});
const plan: LazyFrame = scanParquet(writeParquet(df)).filter(col("id").gt(0n));
const parquet: Promise<DataFrame> = readParquet(writeParquet(df));
const bytes = writeParquet(df);
const range: RangeFile = {
  size: bytes.byteLength,
  async read(offset, length, signal) {
    signal?.throwIfAborted();
    return bytes.subarray(offset, offset + length);
  },
};
const parts: ParquetSource = [range, bytes] as const;
const factory: ParquetSourceFactory = async function* ({ signal }) {
  signal?.throwIfAborted();
  yield range;
  yield bytes;
};
const partitioned: LazyFrame = scanParquet(factory, { limit: 1n });
const combined: Promise<DataFrame> = readParquet(parts);
// @ts-expect-error Each action needs a fresh listing.
scanParquet(factory({}));
const ipc: DataFrame = readIpc(writeIpc(df));
const batches: ArrowBatchSource = (options) => df.intoArrowBatches(options);
const arrowPlan: LazyFrame = scanArrow(batches);
const arrowTable: LazyFrame = scanArrow(df.toArrow());
const ipcChunks: AsyncIterable<Uint8Array> = writeIpcStream(arrowPlan, {
  batchSize: 4,
});
void scanArrow((options) => intoArrowBatches(arrowTable, options));
void scanArrow((options) => arrowPlan.intoArrowBatches(options));
// @ts-expect-error Use a factory to give each action a fresh stream.
scanArrow(df.intoArrowBatches());
const typed: DataFrame = new DataFrame([series]).select(
  col("counts").add(lit(1)),
);
void [
  item,
  row,
  dtype,
  result,
  csv,
  nested,
  files,
  scan,
  plan,
  parquet,
  partitioned,
  combined,
  ipc,
  ipcChunks,
  typed,
];
// @ts-expect-error Unknown casting targets have no physical representation.
col("x").cast("int");
// @ts-expect-error Filter predicates are expressions or masks.
df.filter("id");
// @ts-expect-error Join strategies are checked at compile time.
df.join(df, { on: "id", how: "intersect" });
// @ts-expect-error Rolling windows take a row count.
col("x").rollingSum("5d");
// @ts-expect-error Column inputs contain values.
new DataFrame({ id: 4 });
