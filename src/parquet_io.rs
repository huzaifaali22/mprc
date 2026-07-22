// Generic typed-column Parquet table I/O shared by every indexer/retriever
// module. Schemas in this project use Int64, Utf8, Boolean, or List<Int64>
// columns (the latter for coded multi-value fields like doctor days/timings/specialty).

use arrow::array::{Array, ArrayRef, BooleanArray, Int64Array, Int64Builder, ListArray, ListBuilder, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use std::collections::HashMap;
use std::error::Error;
use std::fs::File;
use std::sync::Arc;

pub enum Column {
    Int64(Vec<i64>),
    Utf8(Vec<Option<String>>),
    ListInt64(Vec<Vec<i64>>),
    Bool(Vec<Option<bool>>),
}

#[derive(Clone, Copy, PartialEq)]
enum ColKind {
    Int64,
    Utf8,
    ListInt64,
    Bool,
}

#[derive(Default)]
pub struct Table {
    pub columns: Vec<(String, Column)>,
    pub num_rows: usize,
}

impl Table {
    pub fn new() -> Self {
        Table::default()
    }

    pub fn add_int64(&mut self, name: &str, data: Vec<i64>) {
        self.num_rows = self.num_rows.max(data.len());
        self.columns.push((name.to_string(), Column::Int64(data)));
    }

    pub fn add_utf8(&mut self, name: &str, data: Vec<Option<String>>) {
        self.num_rows = self.num_rows.max(data.len());
        self.columns.push((name.to_string(), Column::Utf8(data)));
    }

    pub fn add_list_int64(&mut self, name: &str, data: Vec<Vec<i64>>) {
        self.num_rows = self.num_rows.max(data.len());
        self.columns.push((name.to_string(), Column::ListInt64(data)));
    }

    pub fn add_bool(&mut self, name: &str, data: Vec<Option<bool>>) {
        self.num_rows = self.num_rows.max(data.len());
        self.columns.push((name.to_string(), Column::Bool(data)));
    }

    pub fn get_int64(&self, name: &str) -> Option<&Vec<i64>> {
        self.columns.iter().find(|(n, _)| n == name).and_then(|(_, c)| match c {
            Column::Int64(v) => Some(v),
            _ => None,
        })
    }

    pub fn get_utf8(&self, name: &str) -> Option<&Vec<Option<String>>> {
        self.columns.iter().find(|(n, _)| n == name).and_then(|(_, c)| match c {
            Column::Utf8(v) => Some(v),
            _ => None,
        })
    }

    pub fn get_list_int64(&self, name: &str) -> Option<&Vec<Vec<i64>>> {
        self.columns.iter().find(|(n, _)| n == name).and_then(|(_, c)| match c {
            Column::ListInt64(v) => Some(v),
            _ => None,
        })
    }

    pub fn get_bool(&self, name: &str) -> Option<&Vec<Option<bool>>> {
        self.columns.iter().find(|(n, _)| n == name).and_then(|(_, c)| match c {
            Column::Bool(v) => Some(v),
            _ => None,
        })
    }

    pub fn row_str(&self, col: &str, row: usize) -> String {
        self.get_utf8(col)
            .and_then(|v| v.get(row))
            .and_then(|o| o.clone())
            .unwrap_or_default()
    }

    pub fn row_i64(&self, col: &str, row: usize) -> i64 {
        self.get_int64(col).and_then(|v| v.get(row)).copied().unwrap_or(0)
    }

    pub fn row_list_i64(&self, col: &str, row: usize) -> Vec<i64> {
        self.get_list_int64(col).and_then(|v| v.get(row)).cloned().unwrap_or_default()
    }

    pub fn row_bool(&self, col: &str, row: usize) -> bool {
        self.get_bool(col).and_then(|v| v.get(row)).copied().flatten().unwrap_or(false)
    }

    /// Stringifies a cell regardless of the column's underlying type —
    /// for callers (like the FAQ external_ref extractor) that format
    /// arbitrary columns into text without knowing their type ahead of time.
    pub fn row_any_str(&self, col: &str, row: usize) -> String {
        match self.columns.iter().find(|(n, _)| n == col).map(|(_, c)| c) {
            Some(Column::Utf8(v)) => v.get(row).and_then(|o| o.clone()).unwrap_or_default(),
            Some(Column::Int64(v)) => v.get(row).map(|n| n.to_string()).unwrap_or_default(),
            Some(Column::Bool(v)) => v
                .get(row)
                .copied()
                .flatten()
                .map(|b| b.to_string())
                .unwrap_or_default(),
            Some(Column::ListInt64(v)) => v
                .get(row)
                .map(|list| list.iter().map(i64::to_string).collect::<Vec<_>>().join(","))
                .unwrap_or_default(),
            None => String::new(),
        }
    }
}

pub fn write_parquet(path: &str, table: &Table) -> Result<(), Box<dyn Error>> {
    let mut fields = Vec::new();
    let mut arrays: Vec<ArrayRef> = Vec::new();

    for (name, col) in &table.columns {
        match col {
            Column::Int64(v) => {
                fields.push(Field::new(name, DataType::Int64, false));
                arrays.push(Arc::new(Int64Array::from(v.clone())));
            }
            Column::Utf8(v) => {
                fields.push(Field::new(name, DataType::Utf8, true));
                arrays.push(Arc::new(StringArray::from(v.clone())));
            }
            Column::ListInt64(v) => {
                let item_field = Arc::new(Field::new("element", DataType::Int64, true));
                fields.push(Field::new(name, DataType::List(item_field), true));
                let mut builder = ListBuilder::new(Int64Builder::new());
                for row in v {
                    for val in row {
                        builder.values().append_value(*val);
                    }
                    builder.append(true);
                }
                arrays.push(Arc::new(builder.finish()));
            }
            Column::Bool(v) => {
                fields.push(Field::new(name, DataType::Boolean, true));
                arrays.push(Arc::new(BooleanArray::from(v.clone())));
            }
        }
    }

    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(schema.clone(), arrays)?;
    let file = File::create(path)?;
    let mut writer = ArrowWriter::try_new(file, schema, None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

pub fn row_to_json(table: &Table, row: usize) -> serde_json::Value {
    let mut map = serde_json::Map::new();
    for (name, col) in &table.columns {
        let val = match col {
            Column::Int64(v) => serde_json::Value::from(v.get(row).copied().unwrap_or(0)),
            Column::Utf8(v) => match v.get(row).and_then(|o| o.clone()) {
                Some(s) => serde_json::Value::String(s),
                None => serde_json::Value::Null,
            },
            Column::ListInt64(v) => serde_json::Value::Array(
                v.get(row)
                    .cloned()
                    .unwrap_or_default()
                    .into_iter()
                    .map(serde_json::Value::from)
                    .collect(),
            ),
            Column::Bool(v) => match v.get(row).copied().flatten() {
                Some(b) => serde_json::Value::Bool(b),
                None => serde_json::Value::Null,
            },
        };
        map.insert(name.clone(), val);
    }
    serde_json::Value::Object(map)
}

pub fn read_parquet(path: &str) -> Result<Table, Box<dyn Error>> {
    let file = File::open(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let reader = builder.build()?;

    let mut int_cols: HashMap<String, Vec<i64>> = HashMap::new();
    let mut str_cols: HashMap<String, Vec<Option<String>>> = HashMap::new();
    let mut list_cols: HashMap<String, Vec<Vec<i64>>> = HashMap::new();
    let mut bool_cols: HashMap<String, Vec<Option<bool>>> = HashMap::new();
    let mut col_order: Vec<(String, ColKind)> = Vec::new();

    for batch_result in reader {
        let batch = batch_result?;
        let schema = batch.schema();
        for (i, field) in schema.fields().iter().enumerate() {
            let name = field.name().clone();
            let col = batch.column(i);
            match field.data_type() {
                DataType::Int64 => {
                    let arr = col.as_any().downcast_ref::<Int64Array>().unwrap();
                    let entry = int_cols.entry(name.clone()).or_default();
                    for j in 0..arr.len() {
                        entry.push(arr.value(j));
                    }
                    if !col_order.iter().any(|(n, _)| n == &name) {
                        col_order.push((name.clone(), ColKind::Int64));
                    }
                }
                DataType::Utf8 => {
                    let arr = col.as_any().downcast_ref::<StringArray>().unwrap();
                    let entry = str_cols.entry(name.clone()).or_default();
                    for j in 0..arr.len() {
                        entry.push(if arr.is_null(j) {
                            None
                        } else {
                            Some(arr.value(j).to_string())
                        });
                    }
                    if !col_order.iter().any(|(n, _)| n == &name) {
                        col_order.push((name.clone(), ColKind::Utf8));
                    }
                }
                DataType::List(inner_field) if *inner_field.data_type() == DataType::Int64 => {
                    let arr = col.as_any().downcast_ref::<ListArray>().unwrap();
                    let entry = list_cols.entry(name.clone()).or_default();
                    for j in 0..arr.len() {
                        if arr.is_null(j) {
                            entry.push(Vec::new());
                            continue;
                        }
                        let values = arr.value(j);
                        let int_arr = values.as_any().downcast_ref::<Int64Array>().unwrap();
                        let mut row_vec = Vec::with_capacity(int_arr.len());
                        for k in 0..int_arr.len() {
                            if !int_arr.is_null(k) {
                                row_vec.push(int_arr.value(k));
                            }
                        }
                        entry.push(row_vec);
                    }
                    if !col_order.iter().any(|(n, _)| n == &name) {
                        col_order.push((name.clone(), ColKind::ListInt64));
                    }
                }
                DataType::Boolean => {
                    let arr = col.as_any().downcast_ref::<BooleanArray>().unwrap();
                    let entry = bool_cols.entry(name.clone()).or_default();
                    for j in 0..arr.len() {
                        entry.push(if arr.is_null(j) { None } else { Some(arr.value(j)) });
                    }
                    if !col_order.iter().any(|(n, _)| n == &name) {
                        col_order.push((name.clone(), ColKind::Bool));
                    }
                }
                _ => {}
            }
        }
    }

    let mut table = Table::new();
    for (name, kind) in col_order {
        match kind {
            ColKind::Int64 => table.add_int64(&name, int_cols.remove(&name).unwrap_or_default()),
            ColKind::Utf8 => table.add_utf8(&name, str_cols.remove(&name).unwrap_or_default()),
            ColKind::ListInt64 => table.add_list_int64(&name, list_cols.remove(&name).unwrap_or_default()),
            ColKind::Bool => table.add_bool(&name, bool_cols.remove(&name).unwrap_or_default()),
        }
    }

    Ok(table)
}
