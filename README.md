# Polars TypeScript - Analyze DataFrames with lazy queries and expressions

Analyze columnar data with `DataFrame`, `Series`, and reusable expressions. Run a calculation immediately or build a lazy query that reads batches from CSV, NDJSON, or Parquet. Exchange tables with other tools through Arrow IPC and Parquet.

This independent TypeScript implementation follows the [Polars expression model](https://docs.pola.rs/user-guide/concepts/expressions-and-contexts/). The API uses camelCase and JavaScript values. Use it in Node.js and browser bundles.

Node.js 22.15+ · [Quick start](#quick-start) · [Install from source](#install-from-source) · [Compare two execution paths](#compare-two-execution-paths) · [Feature guide](https://github.com/Lakehouse-Typescript/polars-typescript/blob/main/FEATURES.md) · [Recipes](https://github.com/Lakehouse-Typescript/polars-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE)

## Quick start

Run the [orders example](examples/orders.mjs) from the project root.

```sh
npm ci
npm run demo
```

The example joins each order to a price list. The `m:1` check allows many orders to share a SKU and requires a unique price per SKU.

```js
import { DataFrame, col, len, readCsv } from "polars-typescript";

const orders = readCsv(`region,sku,units
West,tea,3
East,tea,2
East,coffee,4
West,coffee,1
East,tea,
`);
const prices = new DataFrame({ sku: ["tea", "coffee"], price: [5, 8] });

const report = await orders
  .lazy()
  .filter(col("units").isNotNull())
  .join(prices, { on: "sku", validate: "m:1" })
  .withColumns(col("units").mul(col("price")).alias("revenue"))
  .groupBy("region")
  .agg(len().alias("orders"), col("units").sum(), col("revenue").sum())
  .sort("revenue", { descending: true })
  .collect();

console.log(report.writeCsv().trimEnd());
```

```csv
region,orders,units,revenue
East,2,6,42
West,2,4,23
```

East sold two teas at 5 each and four coffees at 8 each. The two orders brought in 42.

## Choose a workflow

- Use [eager expressions](GUIDE.md#build-an-expression) to inspect a result immediately.
- [Partition a window](GUIDE.md#calculate-a-moving-average) to compute a rolling metric within each sensor.
- [Scan a file](GUIDE.md#scan-a-file) and inspect the optimized plan before collecting rows.
- [Stream a grouped report](GUIDE.md#stream-a-grouped-report) with memory proportional to the batch size and number of groups.
- [Exchange columnar data](GUIDE.md#exchange-columnar-data) with Arrow and Parquet tools.

<a id="install-a-local-build"></a>

## Install from source

Run these commands from the repository root to test the package in a temporary project. The final command prints `DataFrame`, confirming that the installed package exports it.

```sh
npm install
app=$(mktemp -d)
npm pack --silent --pack-destination "$app"
npm --prefix "$app" install "$app"/*.tgz
(cd "$app" && node --input-type=module -e "import { DataFrame } from 'polars-typescript'; console.log(DataFrame.name)")
```

Import the core API from `polars-typescript` and local file helpers from `polars-typescript/node`.

## Compare two execution paths

Run the orders calculation eagerly and as a lazy query. Sort both results by region before comparing totals. For a second reader, write the rows as [Arrow IPC](https://github.com/Lakehouse-Typescript/arrow-typescript) and check the column types.

[Development and verification](GUIDE.md#development-and-verification) · [Examples](examples)
