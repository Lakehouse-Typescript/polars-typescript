# Feature guide

[Project overview](README.md) · [Quick start](README.md#quick-start) · [Guide](GUIDE.md)

[Frames and series](#frames-and-series) · [Data types](#data-types) · [Expressions](#expressions) · [Grouping and joining](#grouping-and-joining) · [Execution and formats](#execution-and-formats)

[Examples](examples)

## Frames and series

Create a `DataFrame` from a column object, an array of records, or named `Series` instances. Use `new Series(name, values, dtype)` or `new Series(values)` for a single column. Constructors accept arrays, typed arrays, and iterables. Each transformation returns a new result.

| Task                | API                                                                                                      |
| ------------------- | -------------------------------------------------------------------------------------------------------- |
| Inspect layout      | `shape`, `height`, `width`, `columns`, `schema`, `dtypes`, `isEmpty`                                     |
| Access data         | `getColumn`, `getColumns`, `toSeries`, `item`, `row`, `rows`, `iterRows`, `iterSlices`                   |
| Export values       | `toObject`, `toRecords`, `toDicts`, `Series.toArray`, `Series.toList`                                    |
| Transform           | `select`, `withColumns`, `withColumn`, `rename`, `drop`, `cast`, `withRowIndex`, `pipe`                  |
| Choose rows         | `filter`, `sort`, `topK`, `bottomK`, `gather`, `head`, `tail`, `limit`, `slice`, `reverse`               |
| Check duplicates    | `isDuplicated`, `isUnique`, `nUnique`, `unique` with first, last, any, or none                           |
| Combine and reshape | `join`, `joinAsOf`, `concat`, `vstack`, `hstack`, `pivot`, `unpivot`, `explode`, `unnest`, `partitionBy` |
| Summarize           | `describe`, `count`, `nullCount`, `sum`, `mean`, `median`, `min`, `max`, `std`, `var`                    |

`row(i)` returns a named record. `rows()` returns positional arrays in column order. Negative indices count from the end. `toObject()` returns an object of arrays. `equals` compares values and column order, with optional dtype and null checks.

## Data types

Use the exported `types` constants or dtype strings in a schema. `List(inner)` and `Struct(fields)` describe nested values.

| Data type                    | JavaScript representation                  |
| ---------------------------- | ------------------------------------------ |
| `Null`                       | `null`                                     |
| `Boolean`, `String`          | `boolean`, `string`                        |
| `Int32`, `UInt32`, `Float64` | `number`                                   |
| `Int64`, `UInt64`            | `bigint`                                   |
| `Date`                       | JavaScript Date at UTC midnight            |
| `Datetime`                   | JavaScript Date with millisecond precision |
| `Binary`                     | `Uint8Array`                               |
| `List`, `Struct`             | Arrays and named records                   |

Integer-valued numbers in signed 32-bit range infer as `Int32`. Other numbers infer as `Float64`. Typed arrays preserve signed and unsigned 32-bit and 64-bit integers. Both floating-point array widths produce `Float64`. Fixed-width integer arithmetic wraps at the column width. Choose `Int64` before multiplying or summing large integer values. For a floating-point calculation with a `bigint` and a fraction, cast the integer explicitly to `Float64`.

Use `null` for missing values. Input `undefined` and missing record fields also become `null`. A floating-point `NaN` is a present value. Use `fillNull` and `dropNulls` for missing data, and `fillNan` and `dropNans` for floating-point NaNs. A strict cast reports an invalid value. With `{ strict: false }`, the affected cell becomes null.

## Expressions

`col("amount")` references a column. Arithmetic and comparison methods accept expressions or literal values. Use `lit("amount")` to place a literal string in a projection. `select` broadcasts scalar expressions to the length of a column result. A selection of only scalars produces one row. Every expression in a single `withColumns` call reads the same input columns.

| Operation              | Expressions                                                                                                                                                                                     |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Selectors              | `all`, `col(["x", "y"])`, `cs.numeric`, `cs.integer`, `cs.string`, `cs.boolean`, `cs.startsWith`, `cs.endsWith`, `cs.matches`, `exclude`                                                        |
| Names                  | `alias`, `name.prefix`, `name.suffix`, `name.map`                                                                                                                                               |
| Arithmetic             | `add`, `sub`, `mul`, `div`, `floorDiv`, `mod`, `pow`, `neg`, `abs`, `sqrt`, `exp`, `log`, `floor`, `ceil`, `round`, `clip`                                                                      |
| Predicates             | `eq`, `ne`, `eqMissing`, `neMissing`, `gt`, `ge`, `lt`, `le`, `isBetween`, `isIn`, `and`, `or`, `xor`, `not`                                                                                    |
| Conditions             | `when(...).then(...).otherwise(...)`, `coalesce`, `isNull`, `isNotNull`, `isNan`, `isFinite`, `isInfinite`                                                                                      |
| Gaps and differences   | `forwardFill`, `backwardFill`, `interpolate`, `shift`, `diff`, `pctChange`                                                                                                                      |
| Aggregates             | `len`, `count`, `nullCount`, `nUnique`, `first`, `last`, `min`, `max`, `argMin`, `argMax`, `sum`, `product`, `mean`, `median`, `quantile`, `var`, `std`, `any`, `all`, `implode`, `corr`, `cov` |
| Row-wise calculations  | `sumHorizontal`, `meanHorizontal`, `minHorizontal`, `maxHorizontal`, `anyHorizontal`, `allHorizontal`, `concatStr`, `concatList`, `struct`                                                      |
| Ordering and frequency | `rank`, `sort`, `sortBy`, `reverse`, `mode`, `valueCounts`, `unique`, `topK`, `bottomK`                                                                                                         |
| Windows                | `over`, `cumSum`, `cumProd`, `cumCount`, `cumMin`, `cumMax`, `rollingSum`, `rollingMean`, `rollingMin`, `rollingMax`, `rollingMedian`, `rollingStd`, `rollingVar`                               |

`len()` counts rows and `col("x").count()` counts present values. Standard deviation, variance, and covariance default to one degree of freedom. Quantiles default to nearest and also support lower, higher, linear, midpoint, and equiprobable interpolation. `corr` computes Pearson correlation using complete pairs.

String operations under `.str` use JavaScript regular expressions, Unicode code points for character lengths and slices, and UTF-8 for byte lengths. `.dt` uses UTC and ISO dates. `.list` provides element access, slicing, sorting, deduplication, joins, and reductions. `.struct.field(name)` projects a nested field. Use `mapElements(fn, returnType)` for a custom calculation.

## Grouping and joining

`groupBy(...keys).agg(...expressions)` emits groups in order of first appearance. Each scalar result becomes one cell. A column result becomes a list in that cell. `groupByDynamic` supports sorted integer indices with units such as `"5i"` and millisecond dates with fixed intervals in `ms`, `s`, `m`, `h`, `d`, and `w`. Configure the period, offset, closed edges, label, and boundary columns.

Choose `inner`, `left`, `right`, `full`, `semi`, `anti`, or `cross` for `join`. Use `on` for shared column names or `leftOn` and `rightOn` for different names. Set `nullsEqual: true` to match null keys. A full join keeps both sets of keys by default. Use `coalesce: true` to merge them. Validation accepts `1:1`, `1:m`, `m:1`, and `m:m`.

`joinAsOf` matches a sorted key within each optional partition. It supports backward, forward, and nearest searches, numeric or fixed-duration tolerances, and exact-match control. `concat` offers vertical, horizontal, and diagonal modes plus `verticalRelaxed` and `diagonalRelaxed` for compatible dtype promotion.

## Execution and formats

`collect()` returns a promise. `collectSync()` handles in-memory frames and synchronous text and IPC inputs. `collectBatches()` yields frames as an async iterator. `collectSchema()` resolves output types. `explain()` describes a plan from known metadata, and `explainAsync()` also inspects input metadata or a file sample.

The batch planner streams row-local selections, derived columns, filters, and forward slices. It maintains state per group for direct sums, products, counts, minima, maxima, first and last values, Boolean reductions, means, variances, and standard deviations. Sorting, joins, windows, exact quantiles, and list aggregation materialize the relevant input. `collect()` assembles the result in memory. Use `collectBatches()` or a file writer for incremental output.

| Format       | Core API                                                           | Local files via `polars-typescript/node`                           |
| ------------ | ------------------------------------------------------------------ | ------------------------------------------------------------------ |
| CSV          | `readCsv`, `scanCsv`, `writeCsv`                                   | `readCsvFile`, `scanCsvFile`, `writeCsvFile`                       |
| JSON records | `readJson`, `writeJson`                                            | Pass UTF-8 bytes to the core reader                                |
| NDJSON       | `readNdjson`, `scanNdjson`, `writeNdjson`                          | `readNdjsonFile`, `scanNdjsonFile`, `writeNdjsonFile`              |
| Arrow        | `fromArrow`, `scanArrow`, `toArrow`, `intoArrowBatches`            | Pass [record batches](GUIDE.md#scan-arrow-batches) between queries |
| Arrow IPC    | `readIpc`, `scanIpc`, `writeIpc`, `writeIpcStream`                 | Pass IPC bytes to the core reader                                  |
| Parquet      | `readParquet`, `scanParquet`, `writeParquet`, `writeParquetStream` | `readParquetFile`, `scanParquetFile`, `writeParquetFile`           |

Parquet scans accept a single file, an ordered array, or a `ParquetSourceFactory` for a [fresh listing on each action](GUIDE.md#read-partitioned-parquet). Projection and predicate pushdown apply to each partition. A shared row limit can stop the listing early.

Text file scans sample 100 records for inference by default. Provide a schema for a known layout or set `inferSchemaLength: null` to infer from the whole input. JSON writers encode bigints as decimal strings. Arrow supports both signed and unsigned 64-bit values. The Parquet writer stores `UInt32` as a signed 64-bit integer. Choose `Int64` for values in signed range and `String` for larger unsigned identifiers.
