use crate::common::{
    Adj, ArchivedAdj, ArchivedOffsets, Edge, Node, Offsets, SemType, TableInfo, TableType,
};
use chrono::{NaiveDate, NaiveDateTime};
use clap::Parser;
use glob::glob;
use indicatif::{ProgressBar, ProgressStyle};
use polars::prelude::*;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rkyv::rancor::Error;
use serde::Deserialize;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::hash::{BuildHasherDefault, DefaultHasher};
use std::io::{BufReader, BufWriter, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const PBAR_TEMPLATE: &str = "{percent}% {bar} {decimal_bytes}/{decimal_total_bytes} [{elapsed_precise}<{eta_precise}, {decimal_bytes_per_sec}]";

const PRE_FORMAT_VERSION: u32 = 1;

#[derive(Debug, Clone)]
struct ColStat {
    mean: f64,
    std: f64,
}

#[derive(Debug, Default, Clone)]
struct Table {
    table_name: String,
    df: DataFrame,
    col_stats: Vec<ColStat>,
    pcol_name: Option<String>,
    fcol_name_to_ptable_name: HashMap<String, String>,
    tcol_name: Option<String>,
    target_col: Option<String>,
    label_time_col: Option<String>,
    seed_col: Option<String>,
    skip_cols: HashSet<String>,
    node_idx_offset: i64,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct TableSpec {
    #[serde(default)]
    pkey: Option<String>,
    #[serde(default)]
    time_col: Option<String>,
    #[serde(default)]
    fkeys: HashMap<String, String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DatasetManifest {
    name: String,
    #[serde(default)]
    tables: HashMap<String, TableSpec>,

    #[serde(default)]
    #[allow(dead_code)]
    manifest_version: Option<serde_yaml::Value>,
    #[serde(default)]
    #[allow(dead_code)]
    description: Option<serde_yaml::Value>,
    #[serde(default)]
    val_timestamp: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    test_timestamp: Option<serde_yaml::Value>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct TaskManifest {
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    entity_table: Option<String>,
    #[serde(default)]
    entity_col: Option<String>,
    #[serde(default)]
    target_col: Option<String>,
    #[serde(default)]
    task_type: Option<String>,
    #[serde(default)]
    time_col: Option<String>,
    #[serde(default)]
    src_entity_table: Option<String>,
    #[serde(default)]
    src_entity_col: Option<String>,
    #[serde(default)]
    dst_entity_table: Option<String>,
    #[serde(default)]
    dst_entity_col: Option<String>,
    #[serde(default)]
    fkeys: HashMap<String, String>,
    #[serde(default)]
    label_time_col: Option<String>,
    #[serde(default)]
    seed_col: Option<String>,
    #[serde(default)]
    classes: Vec<String>,

    #[serde(default)]
    remove_columns: Vec<(String, String)>,

    #[serde(default)]
    #[allow(dead_code)]
    name: Option<serde_yaml::Value>,
    #[serde(default)]
    #[allow(dead_code)]
    manifest_version: Option<serde_yaml::Value>,
    #[serde(default)]
    #[allow(dead_code)]
    description: Option<serde_yaml::Value>,
    #[serde(default)]
    #[allow(dead_code)]
    timedelta: Option<serde_yaml::Value>,
    #[serde(default)]
    #[allow(dead_code)]
    num_eval_timestamps: Option<serde_yaml::Value>,
    #[serde(default)]
    #[allow(dead_code)]
    eval_k: Option<serde_yaml::Value>,
    #[serde(default)]
    #[allow(dead_code)]
    sql: Option<serde_yaml::Value>,
}

impl TaskManifest {
    fn fkeys(&self) -> HashMap<String, String> {
        let mut m = self.fkeys.clone();
        for (col, table) in [
            (&self.entity_col, &self.entity_table),
            (&self.src_entity_col, &self.src_entity_table),
            (&self.dst_entity_col, &self.dst_entity_table),
        ] {
            if let (Some(c), Some(t)) = (col, table) {
                m.insert(c.clone(), t.clone());
            }
        }
        m
    }
}

fn load_yaml<T: serde::de::DeserializeOwned>(path: &Path) -> T {
    let s = fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed to read {}: {}", path.display(), e));
    serde_yaml::from_str(&s)
        .unwrap_or_else(|e| panic!("failed to parse YAML {}: {}", path.display(), e))
}

fn anyvalue_to_i64(v: &AnyValue) -> Option<i64> {
    match v {
        AnyValue::Int8(x) => Some(*x as i64),
        AnyValue::Int16(x) => Some(*x as i64),
        AnyValue::Int32(x) => Some(*x as i64),
        AnyValue::Int64(x) => Some(*x),
        AnyValue::UInt8(x) => Some(*x as i64),
        AnyValue::UInt16(x) => Some(*x as i64),
        AnyValue::UInt32(x) => Some(*x as i64),
        AnyValue::UInt64(x) => Some(*x as i64),

        AnyValue::Float32(x) => (!x.is_nan()).then_some(*x as i64),
        AnyValue::Float64(x) => (!x.is_nan()).then_some(*x as i64),
        _ => None,
    }
}

fn anyvalue_to_u64(v: &AnyValue) -> Option<u64> {
    match v {
        AnyValue::UInt8(x) => Some(*x as u64),
        AnyValue::UInt16(x) => Some(*x as u64),
        AnyValue::UInt32(x) => Some(*x as u64),
        AnyValue::UInt64(x) => Some(*x),
        AnyValue::Int8(x) => Some(*x as u64),
        AnyValue::Int16(x) => Some(*x as u64),
        AnyValue::Int32(x) => Some(*x as u64),
        AnyValue::Int64(x) => Some(*x as u64),
        _ => None,
    }
}

fn parse_stats_cutoff(s: &str) -> i64 {
    if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(s) {
        return dt.timestamp_nanos_opt().unwrap();
    }
    let dt = NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M:%S%.f")
        .or_else(|_| NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M:%S%.f"))
        .or_else(|_| {
            NaiveDate::parse_from_str(s, "%Y-%m-%d").map(|d| d.and_hms_opt(0, 0, 0).unwrap())
        })
        .unwrap_or_else(|e| panic!("failed to parse val_timestamp {:?}: {}", s, e));
    dt.and_utc().timestamp_nanos_opt().unwrap()
}

fn is_anyvalue_missing(val: Option<AnyValue<'_>>) -> bool {
    match val {
        None | Some(AnyValue::Null) => true,
        Some(AnyValue::Float32(v)) => !v.is_finite(),
        Some(AnyValue::Float64(v)) => !v.is_finite(),
        _ => false,
    }
}

fn fk_parent_idxs(v: &AnyValue) -> Vec<i64> {
    match v {
        AnyValue::Null => Vec::new(),
        AnyValue::List(series) => series.iter().filter_map(|x| anyvalue_to_i64(&x)).collect(),
        scalar => anyvalue_to_i64(scalar).into_iter().collect(),
    }
}

fn normalize_df(df: DataFrame) -> DataFrame {
    let casts: Vec<Expr> = df
        .iter()
        .filter_map(|s| {
            let name = s.name().to_string();
            match s.dtype() {
                DataType::Date | DataType::Datetime(_, _) => Some(
                    col(name.as_str())
                        .cast(DataType::Datetime(TimeUnit::Nanoseconds, None))
                        .alias(name.as_str()),
                ),
                DataType::Categorical(_, _) => Some(
                    col(name.as_str())
                        .cast(DataType::String)
                        .alias(name.as_str()),
                ),
                _ => None,
            }
        })
        .collect();
    if casts.is_empty() {
        return df;
    }
    df.lazy()
        .with_columns(casts)
        .collect()
        .expect("failed to normalize column dtypes")
}

const IDENTIFIER_COL: &str = "identifier";

const IDENTIFIABILITY_MIN: f64 = 0.5;

const IDENTIFIABILITY_SAMPLE: usize = 1_000_000;

#[derive(Debug, Clone, Copy, PartialEq)]
enum IdentifierPolicy {
    None,

    Empty,

    EmptyOrTime,

    Threshold,
}

impl IdentifierPolicy {
    fn from_env() -> Self {
        match std::env::var("RT_IDENTIFIER_POLICY").as_deref() {
            Ok("none") => Self::None,
            Ok("empty") => Self::Empty,
            Ok("empty_or_time") => Self::EmptyOrTime,
            Ok("threshold") | Err(_) => Self::Threshold,
            Ok(other) => panic!(
                "unknown RT_IDENTIFIER_POLICY {other:?}; \
                 expected none|empty|empty_or_time|threshold"
            ),
        }
    }
}

fn ensure_emittable(
    df: DataFrame,
    table_name: &str,
    table_type: &TableType,
    pcol_name: &Option<String>,
    fcol_name_to_ptable_name: &HashMap<String, String>,
    tcol_name: &Option<String>,
    stats_cutoff: Option<i64>,
) -> DataFrame {
    if !matches!(table_type, TableType::Db) {
        return df;
    }
    let check_df = match (stats_cutoff, tcol_name) {
        (Some(cutoff), Some(tcol)) => {
            if let Ok(col) = df.column(tcol)
                && let Ok(dt) = col.datetime()
            {
                let mask = dt.physical().lt_eq(cutoff);
                df.filter(&mask).unwrap()
            } else {
                df.clone()
            }
        }
        _ => df.clone(),
    };
    if check_df.height() == 0 {
        return df;
    }
    let is_structural = |name: &str| -> bool {
        pcol_name.as_deref() == Some(name)
            || fcol_name_to_ptable_name.contains_key(name)
            || tcol_name.as_deref() == Some(name)
    };

    let constant: Vec<String> = check_df
        .iter()
        .filter(|s| !is_structural(s.name().as_str()))
        .filter(|s| s.n_unique().map(|n| n <= 1).unwrap_or(false))
        .map(|s| s.name().to_string())
        .collect();
    let mut df = if constant.is_empty() {
        df
    } else {
        println!(
            "  {}: dropping {} constant column(s): {:?}",
            table_name,
            constant.len(),
            constant
        );
        df.drop_many(&constant)
    };

    let emitted: Vec<String> = df
        .iter()
        .filter(|s| {
            let n = s.name().as_str();
            pcol_name.as_deref() != Some(n) && !fcol_name_to_ptable_name.contains_key(n)
        })
        .map(|s| s.name().to_string())
        .collect();

    let identifiability = if emitted.is_empty() {
        0.0
    } else {
        let n_sample = check_df.height().min(IDENTIFIABILITY_SAMPLE);
        if n_sample == 0 {
            1.0
        } else {
            let sample = check_df
                .select(emitted.iter().map(|s| s.as_str()))
                .expect("failed to select emitted columns")
                .head(Some(n_sample));
            let distinct = sample
                .unique_stable(None, UniqueKeepStrategy::First, None)
                .map(|d| d.height())
                .unwrap_or(n_sample);
            distinct as f64 / n_sample as f64
        }
    };

    let policy = IdentifierPolicy::from_env();
    let only_time = !emitted.is_empty()
        && emitted.len() == 1
        && tcol_name.as_deref() == Some(emitted[0].as_str());
    let needs_identifier = match policy {
        IdentifierPolicy::None => false,
        IdentifierPolicy::Empty => emitted.is_empty(),
        IdentifierPolicy::EmptyOrTime => emitted.is_empty() || only_time,
        IdentifierPolicy::Threshold => identifiability < IDENTIFIABILITY_MIN,
    };

    if needs_identifier {
        let n = df.height();
        let mut hasher = DefaultHasher::new();
        std::hash::Hash::hash(table_name, &mut hasher);
        let mut rng = StdRng::seed_from_u64(std::hash::Hasher::finish(&hasher));
        let vals: Vec<f64> = (0..n)
            .map(|_| {
                let u1: f64 = rand::Rng::random_range(&mut rng, f64::MIN_POSITIVE..1.0);
                let u2: f64 = rand::Rng::random_range(&mut rng, 0.0..1.0);
                (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
            })
            .collect();
        println!(
            "  {}: policy={:?} identifiability={:.4} emitted={:?} -- adding synthetic \
             `{}` ~ N(0,1) so its {} rows can be told apart",
            table_name, policy, identifiability, emitted, IDENTIFIER_COL, n
        );
        df.with_column(Series::new(IDENTIFIER_COL.into(), vals))
            .expect("failed to add identifier column");
    }
    df
}

#[derive(Parser)]
pub struct Cli {
    #[arg(long)]
    pub dataset_dir: String,

    #[arg(long)]
    pub out_dir: String,

    #[arg(long, default_value_t = false)]
    pub skip_tasks: bool,

    #[arg(long, default_value_t = false)]
    pub skip_db: bool,

    #[arg(long)]
    pub source: Option<String>,

    #[arg(long)]
    pub base_pre_dir: Option<String>,
}

fn anyvalue_to_class_str(v: &AnyValue) -> Option<String> {
    match v {
        AnyValue::Null => None,
        AnyValue::String(s) => Some(s.to_string()),
        AnyValue::StringOwned(s) => Some(s.to_string()),
        AnyValue::Boolean(x) => Some(x.to_string()),
        AnyValue::Int8(x) => Some(x.to_string()),
        AnyValue::Int16(x) => Some(x.to_string()),
        AnyValue::Int32(x) => Some(x.to_string()),
        AnyValue::Int64(x) => Some(x.to_string()),
        AnyValue::UInt8(x) => Some(x.to_string()),
        AnyValue::UInt16(x) => Some(x.to_string()),
        AnyValue::UInt32(x) => Some(x.to_string()),
        AnyValue::UInt64(x) => Some(x.to_string()),
        AnyValue::Float32(x) => {
            if !x.is_finite() {
                None
            } else if x.fract() == 0.0 {
                Some((*x as i64).to_string())
            } else {
                Some(x.to_string())
            }
        }
        AnyValue::Float64(x) => {
            if !x.is_finite() {
                None
            } else if x.fract() == 0.0 {
                Some((*x as i64).to_string())
            } else {
                Some(x.to_string())
            }
        }
        other => Some(other.to_string()),
    }
}

struct ReadSpec {
    path: PathBuf,
    table_name: String,
    table_type: TableType,
    pcol_name: Option<String>,
    fcol_name_to_ptable_name: HashMap<String, String>,
    tcol_name: Option<String>,
    target_col: Option<String>,
    label_time_col: Option<String>,
    seed_col: Option<String>,
    skip_cols: HashSet<String>,
}

fn split_rank(t: &TableType) -> u8 {
    match t {
        TableType::Db => 0,
        TableType::Train => 1,
        TableType::Val => 2,
        TableType::Test => 3,
    }
}

pub fn main(cli: Cli) {
    let dataset_dir = Path::new(&cli.dataset_dir);
    let manifest: DatasetManifest = load_yaml(&dataset_dir.join("manifest.yaml"));
    let name = manifest.name.clone();
    let stats_cutoff: Option<i64> = manifest.val_timestamp.as_deref().map(parse_stats_cutoff);
    println!("preprocessing dataset {:?} from {:?}", name, dataset_dir);

    let mut specs: Vec<ReadSpec> = Vec::new();
    let mut label_time_tables: BTreeSet<String> = BTreeSet::new();
    let mut has_node_seeds = false;

    struct BasePre {
        dir: PathBuf,
        num_db_tables: usize,
        num_nodes: i64,
        max_f2p_nbrs: usize,
        dt_mean: f64,
        dt_std: f64,
        dt_cnt: usize,
        table_info: HashMap<String, TableInfo>,
        text_vec: Vec<String>,
        column_index: HashMap<String, i32>,
        offsets: Vec<i64>,
        p2f_adj: Adj,
        timestamps_us: Vec<i64>,
    }

    let base_pre: Option<BasePre> = cli.base_pre_dir.as_deref().map(|base_str| {
        let dir = PathBuf::from(base_str);
        let base_meta: serde_json::Value =
            serde_json::from_reader(BufReader::new(fs::File::open(dir.join("meta.json")).unwrap()))
                .unwrap();
        assert_eq!(
            base_meta["num_task_tables"].as_u64().unwrap_or(0),
            0,
            "base_pre_dir {} must be preprocessed with skip_tasks=true",
            dir.display()
        );
        if let Some(arr) = base_meta
            .get("label_time_tables")
            .and_then(|v| v.as_array())
        {
            for v in arr {
                if let Some(s) = v.as_str() {
                    label_time_tables.insert(s.to_string());
                }
            }
        }
        let table_info: HashMap<String, TableInfo> = serde_json::from_reader(BufReader::new(
            fs::File::open(dir.join("table_info.json")).unwrap(),
        ))
        .unwrap();
        let text_vec: Vec<String> =
            serde_json::from_reader(BufReader::new(fs::File::open(dir.join("text.json")).unwrap()))
                .unwrap();
        let column_index: HashMap<String, i32> = serde_json::from_reader(BufReader::new(
            fs::File::open(dir.join("column_index.json")).unwrap(),
        ))
        .unwrap();
        let mut off_bytes = Vec::new();
        BufReader::new(fs::File::open(dir.join("offsets.rkyv")).unwrap())
            .read_to_end(&mut off_bytes)
            .unwrap();
        let offsets = rkyv::deserialize::<Offsets, Error>(
            rkyv::access::<ArchivedOffsets, Error>(&off_bytes).unwrap(),
        )
        .unwrap()
        .offsets;
        let mut adj_bytes = Vec::new();
        BufReader::new(fs::File::open(dir.join("p2f_adj.rkyv")).unwrap())
            .read_to_end(&mut adj_bytes)
            .unwrap();
        let p2f_adj = rkyv::deserialize::<Adj, Error>(
            rkyv::access::<ArchivedAdj, Error>(&adj_bytes).unwrap(),
        )
        .unwrap();
        let mut ts_bytes = Vec::new();
        BufReader::new(fs::File::open(dir.join("timestamps_us.bin")).unwrap())
            .read_to_end(&mut ts_bytes)
            .unwrap();
        assert_eq!(
            ts_bytes.len() % 8,
            0,
            "base_pre_dir {} timestamps_us.bin has non-multiple-of-8 length {}",
            dir.display(),
            ts_bytes.len()
        );
        let timestamps_us: Vec<i64> = ts_bytes
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let num_nodes = timestamps_us.len() as i64;
        assert_eq!(
            offsets.len(),
            num_nodes as usize + 1,
            "base_pre_dir {} offsets.rkyv len {} does not match {} nodes",
            dir.display(),
            offsets.len(),
            num_nodes
        );
        assert_eq!(
            p2f_adj.adj.len(),
            num_nodes as usize,
            "base_pre_dir {} p2f_adj.rkyv len {} does not match {} nodes",
            dir.display(),
            p2f_adj.adj.len(),
            num_nodes
        );
        let num_db_tables = base_meta["num_db_tables"].as_u64().unwrap_or(0) as usize;
        let max_f2p_nbrs = base_meta["max_f2p_nbrs"].as_u64().unwrap_or(0) as usize;
        let dt_mean = base_meta["dt_mean"].as_f64().unwrap_or(0.0);
        let dt_std = base_meta["dt_std"].as_f64().unwrap_or(1.0);
        let dt_cnt = base_meta["dt_cnt"].as_u64().unwrap_or(0) as usize;
        BasePre {
            dir,
            num_db_tables,
            num_nodes,
            max_f2p_nbrs,
            dt_mean,
            dt_std,
            dt_cnt,
            table_info,
            text_vec,
            column_index,
            offsets,
            p2f_adj,
            timestamps_us,
        }
    });

    let num_db_tables = if let Some(ref bp) = base_pre {
        bp.num_db_tables
    } else {
        let mut db_specs: Vec<ReadSpec> = Vec::new();
        for entry in glob(&format!("{}/db/*.parquet", dataset_dir.display())).unwrap() {
            let path = entry.unwrap();
            let stem = path.file_stem().unwrap().to_str().unwrap().to_string();
            let spec = manifest.tables.get(&stem).cloned().unwrap_or_else(|| {
                eprintln!(
                    "warning: table {:?} not in manifest; treating as relation-free",
                    stem
                );
                TableSpec::default()
            });
            db_specs.push(ReadSpec {
                path,
                table_name: stem,
                table_type: TableType::Db,
                pcol_name: spec.pkey,
                fcol_name_to_ptable_name: spec.fkeys,
                tcol_name: spec.time_col,
                target_col: None,
                label_time_col: None,
                seed_col: None,
                skip_cols: HashSet::new(),
            });
        }
        db_specs.sort_by(|a, b| a.path.cmp(&b.path));
        let n = db_specs.len();
        specs.extend(db_specs);
        n
    };

    let mut num_task_tables = 0usize;

    struct MclfTaskSpec {
        task_name: String,
        kind: Option<String>,
        entity_table: Option<String>,
        target_col: String,
        explicit_classes: Vec<String>,
    }

    let mut mclf_specs: Vec<MclfTaskSpec> = Vec::new();
    let mut tasks_meta: Vec<serde_json::Value> = Vec::new();
    if !cli.skip_tasks {
        let mut task_specs: Vec<ReadSpec> = Vec::new();
        for task_entry in glob(&format!("{}/tasks/*", dataset_dir.display())).unwrap() {
            let task_dir = task_entry.unwrap();
            let tm_path = task_dir.join("manifest.yaml");
            if !task_dir.is_dir() || !tm_path.exists() {
                continue;
            }
            let tm: TaskManifest = load_yaml(&tm_path);

            if tm.task_type.as_deref() == Some("recommendation") {
                continue;
            }
            let task_name = task_dir.file_name().unwrap().to_str().unwrap().to_string();
            assert!(
                !(base_pre.is_some() && tm.kind.as_deref() == Some("autocomplete")),
                "base_pre_dir is not supported for autocomplete task {}",
                task_name
            );
            if tm.label_time_col.is_some() {
                label_time_tables.insert(task_name.clone());
            }
            if tm.seed_col.is_some() {
                has_node_seeds = true;
            }
            if tm.task_type.as_deref() == Some("multiclass_classification")
                && let Some(ref tc) = tm.target_col
            {
                mclf_specs.push(MclfTaskSpec {
                    task_name: task_name.clone(),
                    kind: tm.kind.clone(),
                    entity_table: tm.entity_table.clone(),
                    target_col: tc.clone(),
                    explicit_classes: tm.classes.clone(),
                });
            }
            let fkeys = tm.fkeys();
            let skip_cols: HashSet<String> = tm
                .remove_columns
                .iter()
                .filter(|(tbl, _)| tbl == &task_name)
                .map(|(_, c)| c.clone())
                .collect();
            if let Some(tcol) = tm.target_col.as_deref() {
                assert!(
                    !skip_cols.contains(tcol),
                    "remove_columns for task {} must not drop target_col {}",
                    task_name,
                    tcol
                );
            }
            let mut splits: Vec<&str> = Vec::new();
            for (stem, table_type) in [
                ("train", TableType::Train),
                ("val", TableType::Val),
                ("test", TableType::Test),
            ] {
                let path = task_dir.join(format!("{}.parquet", stem));
                if path.exists() {
                    splits.push(stem);
                    task_specs.push(ReadSpec {
                        path,
                        table_name: task_name.clone(),
                        table_type,
                        pcol_name: None,
                        fcol_name_to_ptable_name: fkeys.clone(),
                        tcol_name: tm.time_col.clone(),
                        target_col: tm.target_col.clone(),
                        label_time_col: tm.label_time_col.clone(),
                        seed_col: tm.seed_col.clone(),
                        skip_cols: skip_cols.clone(),
                    });
                }
            }
            let mut task_meta = serde_json::json!({
                "name": task_name,


                "kind": tm.kind,
                "target_col": tm.target_col,
                "task_type": tm.task_type,
                "entity_table": tm.entity_table,
                "time_col": tm.time_col,
                "splits": splits,
            });

            if !tm.remove_columns.is_empty() {
                task_meta["remove_columns"] = serde_json::json!(tm.remove_columns);
            }
            tasks_meta.push(task_meta);
        }
        task_specs.sort_by(|a, b| {
            a.table_name
                .cmp(&b.table_name)
                .then_with(|| split_rank(&a.table_type).cmp(&split_rank(&b.table_type)))
        });
        num_task_tables = task_specs.len();
        specs.extend(task_specs);
    }
    tasks_meta.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));

    println!(
        "found {} database table(s) and {} task label table(s)",
        num_db_tables, num_task_tables
    );

    println!("reading tables...");
    let tic = Instant::now();
    let mut table_map = HashMap::with_hasher(BuildHasherDefault::<DefaultHasher>::new());
    let base_num_nodes: i64 = base_pre.as_ref().map(|b| b.num_nodes).unwrap_or(0);
    let mut num_rows_sum: i64 = base_num_nodes;
    let mut num_cells_sum: i64 = 0;

    for spec in specs {
        let mut file = fs::File::open(&spec.path).unwrap();
        let df = ParquetReader::new(&mut file).finish().unwrap();
        let df = normalize_df(df);

        let table_name = spec.table_name;
        let table_type = spec.table_type;
        let pcol_name = spec.pcol_name;
        let fcol_name_to_ptable_name = spec.fcol_name_to_ptable_name;
        let tcol_name = spec.tcol_name;

        if let Some(ltcol) = spec.label_time_col.as_deref() {
            assert!(
                df.column(ltcol).is_ok(),
                "label_time_col {} is missing from {} ({:?})",
                ltcol,
                table_name,
                table_type
            );
        }
        if let Some(scol) = spec.seed_col.as_deref() {
            assert!(
                df.column(scol).is_ok(),
                "seed_col {} is missing from {} ({:?})",
                scol,
                table_name,
                table_type
            );
        }

        let df = ensure_emittable(
            df,
            &table_name,
            &table_type,
            &pcol_name,
            &fcol_name_to_ptable_name,
            &tcol_name,
            stats_cutoff,
        );

        println!(
            "read table {} of type {:?} with shape {:?}",
            table_name,
            table_type,
            df.shape()
        );
        if let Some(tcol) = tcol_name.as_deref() {
            match df.column(tcol).map(|c| c.dtype()) {
                Ok(DataType::Datetime(_, _)) => {}
                Ok(dtype) => eprintln!(
                    "warning: time column {} of {} ({:?}) has dtype {}, not a date or \
                     datetime, so its rows get no timestamp and are visible from every \
                     seed time; cast it to a timestamp before preprocessing",
                    tcol, table_name, table_type, dtype
                ),
                Err(_) => eprintln!(
                    "warning: time column {} is not a column of {} ({:?}), so its rows \
                     get no timestamp",
                    tcol, table_name, table_type
                ),
            }
        }
        let table_key = (table_name.clone(), table_type.clone());

        let num_rows = df.height() as i64;
        let num_cells = num_rows * df.width() as i64;
        table_map.insert(
            table_key,
            Table {
                table_name,
                df,
                col_stats: Vec::new(),
                pcol_name,
                fcol_name_to_ptable_name,
                tcol_name,
                target_col: spec.target_col,
                label_time_col: spec.label_time_col,
                seed_col: spec.seed_col,
                skip_cols: spec.skip_cols,
                node_idx_offset: num_rows_sum,
            },
        );
        num_rows_sum += num_rows;
        num_cells_sum += num_cells;
    }
    assert!(
        i32::try_from(num_rows_sum).is_ok(),
        "total row count {} overflows i32",
        num_rows_sum
    );
    println!("done in {:?}.", tic.elapsed());

    let mut text_to_idx: HashMap<String, i32> = HashMap::new();
    let mut column_name_to_idx: Vec<(String, i32)> = Vec::new();
    if let Some(ref bp) = base_pre {
        for (idx, s) in bp.text_vec.iter().enumerate() {
            text_to_idx.insert(s.clone(), idx as i32);
        }
        for (k, &v) in &bp.column_index {
            column_name_to_idx.push((k.clone(), v));
        }
    }

    struct MclfMapping {
        class_to_idx: HashMap<String, i32>,
        class_text_idxs: Vec<i32>,
    }

    let mut mclf_targets: HashMap<(String, String), MclfMapping> = HashMap::new();
    let mut mclf_meta_by_task: HashMap<String, (Vec<String>, Vec<i32>)> = HashMap::new();
    for ms in &mclf_specs {
        let classes: Vec<String> = if !ms.explicit_classes.is_empty() {
            ms.explicit_classes.clone()
        } else {
            let mut uniq: HashSet<String> = HashSet::new();
            if let Some(t) = table_map.get(&(ms.task_name.clone(), TableType::Train))
                && let Ok(c) = t.df.column(&ms.target_col)
            {
                for v in c.as_materialized_series().iter() {
                    if let Some(s) = anyvalue_to_class_str(&v) {
                        uniq.insert(s);
                    }
                }
            } else if let Some(ref et) = ms.entity_table
                && let Some(t) = table_map.get(&(et.clone(), TableType::Db))
                && let Ok(c) = t.df.column(&ms.target_col)
            {
                for v in c.as_materialized_series().iter() {
                    if let Some(s) = anyvalue_to_class_str(&v) {
                        uniq.insert(s);
                    }
                }
            }
            let mut v: Vec<String> = uniq.into_iter().collect();
            v.sort();
            v
        };
        assert!(
            classes.len() >= 2,
            "multiclass task {} requires at least 2 classes, got {:?}",
            ms.task_name,
            classes
        );
        let mut class_to_idx = HashMap::new();
        let mut class_text_idxs = Vec::with_capacity(classes.len());
        for (ci, cname) in classes.iter().enumerate() {
            let l = text_to_idx.len() as i32;
            let tidx = *text_to_idx.entry(cname.clone()).or_insert_with(|| l);
            let prev = class_to_idx.insert(cname.clone(), ci as i32);
            assert!(
                prev.is_none(),
                "duplicate class {:?} in multiclass task {}",
                cname,
                ms.task_name
            );
            class_text_idxs.push(tidx);
        }
        mclf_targets.insert(
            (ms.task_name.clone(), ms.target_col.clone()),
            MclfMapping {
                class_to_idx: class_to_idx.clone(),
                class_text_idxs: class_text_idxs.clone(),
            },
        );
        if ms.kind.as_deref() == Some("autocomplete")
            && let Some(ref et) = ms.entity_table
        {
            mclf_targets.insert(
                (et.clone(), ms.target_col.clone()),
                MclfMapping {
                    class_to_idx,
                    class_text_idxs: class_text_idxs.clone(),
                },
            );
        }
        mclf_meta_by_task.insert(ms.task_name.clone(), (classes, class_text_idxs));
    }
    for tm in &mut tasks_meta {
        if let Some(tname) = tm["name"].as_str()
            && let Some((classes, class_text_idxs)) = mclf_meta_by_task.get(tname)
        {
            tm["classes"] = serde_json::json!(classes);
            tm["class_text_idxs"] = serde_json::json!(class_text_idxs);
        }
    }

    println!("computing column stats...");
    let tic = Instant::now();
    let use_base_dt = base_pre.as_ref().is_some_and(|b| b.dt_cnt > 1);
    let mut dt_cnt: usize = base_pre.as_ref().map(|b| b.dt_cnt).unwrap_or(0);
    let mut dt_mean: f64 = base_pre.as_ref().map(|b| b.dt_mean).unwrap_or(0.0);
    let mut dt_m2: f64 = 0.0;

    let mut ordered_keys: Vec<(String, TableType)> = table_map.keys().cloned().collect();
    ordered_keys.sort_by_key(|k| table_map[k].node_idx_offset);

    for key in &ordered_keys {
        let (_, table_type) = key;
        if matches!(table_type, TableType::Val | TableType::Test) {
            continue;
        }
        let table = table_map.get_mut(key).unwrap();
        let stats_df = match (table_type, stats_cutoff, &table.tcol_name) {
            (TableType::Db, Some(cutoff), Some(tcol_name)) => {
                let tcol = table.df.column(tcol_name).unwrap();
                assert!(
                    *tcol.dtype() == DataType::Datetime(TimeUnit::Nanoseconds, None),
                    "time column {} of {} has dtype {:?}",
                    tcol_name,
                    table.table_name,
                    tcol.dtype()
                );
                let mask = tcol.datetime().unwrap().physical().lt_eq(cutoff);
                let stats_df = table.df.filter(&mask).unwrap();
                println!(
                    "  {}: column stats from {}/{} rows up to val_timestamp",
                    table.table_name,
                    stats_df.height(),
                    table.df.height()
                );
                stats_df
            }
            _ => table.df.clone(),
        };
        for col in stats_df.iter() {
            let cname = col.name().as_str();
            let hidden = table.label_time_col.as_deref() == Some(cname)
                || table.seed_col.as_deref() == Some(cname)
                || table.skip_cols.contains(cname)
                || mclf_targets.contains_key(&(table.table_name.clone(), cname.to_string()));
            if hidden {
                table.col_stats.push(ColStat {
                    mean: 0.0,
                    std: 1.0,
                });
                continue;
            }
            let col = col.rechunk();
            match col.dtype() {
                DataType::Boolean => {
                    let col_float = col.cast(&DataType::Float64).unwrap().drop_nulls();
                    let col_mean = col_float.mean().unwrap_or(0.0);
                    let col_std = col_float.std(1).unwrap_or(1.0);
                    let col_std = if col_std == 0.0 { 1.0 } else { col_std };
                    table.col_stats.push(ColStat {
                        mean: col_mean,
                        std: col_std,
                    });
                }
                DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
                | DataType::UInt64
                | DataType::Float64
                | DataType::Float32
                | DataType::Duration(_) => {
                    let col = if matches!(col.dtype(), DataType::Duration(_)) {
                        col.cast(&DataType::Int64).unwrap()
                    } else {
                        col
                    };
                    let col = col.cast(&DataType::Float64).unwrap().drop_nulls();
                    let col = col.filter(&col.is_not_nan().unwrap()).unwrap();
                    let mean = col.mean().unwrap_or(0.0);
                    let std = col.std(1).unwrap_or(1.0);
                    let std = if std == 0.0 { 1.0 } else { std };
                    table.col_stats.push(ColStat { mean, std });
                }
                DataType::Datetime(u, _) => {
                    if !use_base_dt {
                        let col = if *u != TimeUnit::Nanoseconds {
                            col.cast(&DataType::Datetime(TimeUnit::Nanoseconds, None))
                                .unwrap()
                        } else {
                            col.clone()
                        };
                        assert!(*col.dtype() == DataType::Datetime(TimeUnit::Nanoseconds, None));
                        let col = col.cast(&DataType::Float64).unwrap().drop_nulls();
                        let col = col.filter(&col.is_not_nan().unwrap()).unwrap();
                        for x in col.iter() {
                            let AnyValue::Float64(f) = x else { panic!() };
                            dt_cnt += 1;
                            let delta = f - dt_mean;
                            dt_mean += delta / dt_cnt as f64;
                            let delta2 = f - dt_mean;
                            dt_m2 += delta * delta2;
                        }
                    }
                    table.col_stats.push(ColStat {
                        mean: 0.0,
                        std: 0.0,
                    });
                }
                _ => table.col_stats.push(ColStat {
                    mean: 0.0,
                    std: 0.0,
                }),
            }
        }
    }

    let dt_std = if use_base_dt {
        let s = base_pre.as_ref().unwrap().dt_std;
        if s == 0.0 { 1.0 } else { s }
    } else if dt_cnt > 1 {
        let s = (dt_m2 / dt_cnt as f64).sqrt();
        if s == 0.0 { 1.0 } else { s }
    } else {
        1.0
    };

    let mut col_stats_map = HashMap::new();
    for ((table_name, table_type), table) in &table_map {
        if table_type == &TableType::Train {
            col_stats_map.insert(table_name.clone(), table.col_stats.clone());
        }
    }
    for ((table_name, table_type), table) in &mut table_map {
        match table_type {
            TableType::Val | TableType::Test => {
                table.col_stats = col_stats_map.get(table_name).unwrap().clone();
            }
            _ => {}
        }
    }
    println!("done in {:?}.", tic.elapsed());

    println!("making node vector...");
    let tic = Instant::now();
    let pbar = ProgressBar::new(num_cells_sum as u64).with_style(
        ProgressStyle::default_bar()
            .template(PBAR_TEMPLATE)
            .unwrap(),
    );
    let new_nodes_count = (num_rows_sum - base_num_nodes) as usize;
    let mut node_vec = (0..new_nodes_count)
        .map(|_| Node::default())
        .collect::<Vec<_>>();
    let mut p2f_adj = if let Some(ref bp) = base_pre {
        let mut adj = Vec::with_capacity(num_rows_sum as usize);
        adj.extend(bp.p2f_adj.adj.iter().cloned());
        adj.resize_with(num_rows_sum as usize, Vec::new);
        Adj { adj }
    } else {
        Adj {
            adj: vec![Vec::new(); num_rows_sum as usize],
        }
    };
    let mut touched_parents: HashSet<usize> = HashSet::new();
    let mut timestamps_us = if let Some(ref bp) = base_pre {
        let mut v = Vec::with_capacity(num_rows_sum as usize);
        v.extend_from_slice(&bp.timestamps_us);
        v.resize(num_rows_sum as usize, i64::MIN);
        v
    } else {
        vec![i64::MIN; num_rows_sum as usize]
    };
    let mut label_times_us = if let Some(ref bp) = base_pre {
        let mut v = Vec::with_capacity(num_rows_sum as usize);
        v.extend_from_slice(&bp.timestamps_us);
        v.resize(num_rows_sum as usize, i64::MIN);
        v
    } else {
        vec![i64::MIN; num_rows_sum as usize]
    };
    let mut node_is_same_horizon = vec![false; num_rows_sum as usize];
    let mut node_seeds = vec![0u64; num_rows_sum as usize];
    let mut db_parent_offsets: HashMap<String, i64> = HashMap::new();
    if let Some(ref bp) = base_pre {
        for (k, info) in &bp.table_info {
            if let Some(tname) = k.strip_suffix(":Db") {
                db_parent_offsets.insert(tname.to_string(), info.node_idx_offset as i64);
            }
        }
    }
    for ((tname, ttype), t) in &table_map {
        if *ttype == TableType::Db {
            db_parent_offsets.insert(tname.clone(), t.node_idx_offset);
        }
    }

    for key in &ordered_keys {
        let (_, table_type) = key;
        let table = &table_map[key];
        if cli.skip_db && table_type == &TableType::Db {
            println!(
                "skipping table {} of type {:?}",
                table.table_name, table_type
            );
            continue;
        }

        let l = text_to_idx.len() as i32;
        let table_name_idx = *text_to_idx
            .entry(table.table_name.clone())
            .or_insert_with(|| l);

        let is_db = table_type == &TableType::Db;
        let has_lt = table.label_time_col.is_some();
        let tcol_rechunked = table
            .tcol_name
            .as_deref()
            .and_then(|c| table.df.column(c).ok())
            .map(|c| c.rechunk());
        let tcol_dt = tcol_rechunked.as_ref().and_then(|c| c.datetime().ok());
        let ltcol_rechunked = table
            .label_time_col
            .as_deref()
            .and_then(|c| table.df.column(c).ok())
            .map(|c| c.rechunk());
        let ltcol_dt = ltcol_rechunked.as_ref().and_then(|c| c.datetime().ok());
        let target_rechunked = table
            .target_col
            .as_deref()
            .and_then(|c| table.df.column(c).ok())
            .map(|c| c.rechunk());
        let seed_rechunked = table
            .seed_col
            .as_deref()
            .and_then(|c| table.df.column(c).ok())
            .map(|c| c.rechunk());

        for r in 0..table.df.height() {
            let node_idx =
                i32::try_from(table.node_idx_offset + r as i64).expect("node index overflow");
            let idx = node_idx as usize;
            let local_idx = (node_idx as i64 - base_num_nodes) as usize;
            let node = &mut node_vec[local_idx];
            node.is_task_node = !is_db;
            node.node_idx = node_idx;
            node.table_name_idx = table_name_idx;
            let ts_ns = tcol_dt.and_then(|dt| dt.get(r));
            node.timestamp = ts_ns.map(|v| {
                v.div_euclid(1_000_000_000)
                    .clamp(i32::MIN as i64, i32::MAX as i64) as i32
            });
            let ts_us = ts_ns.map(|v| v.div_euclid(1_000)).unwrap_or(i64::MIN);
            timestamps_us[idx] = ts_us;
            let target_missing = !is_db
                && target_rechunked
                    .as_ref()
                    .is_some_and(|c| is_anyvalue_missing(c.get(r).ok()));
            label_times_us[idx] = if is_db {
                ts_us
            } else if target_missing {
                i64::MAX
            } else if has_lt {
                ltcol_dt
                    .and_then(|dt| dt.get(r))
                    .map(|v| v.div_euclid(1_000))
                    .unwrap_or(i64::MAX)
            } else {
                ts_us
            };
            node_is_same_horizon[idx] = !is_db && !has_lt;
            if let Some(scol) = seed_rechunked.as_ref()
                && let Ok(val) = scol.get(r)
                && let Some(seed) = anyvalue_to_u64(&val)
            {
                node_seeds[idx] = seed;
            }
        }

        for (col, col_stat) in table.df.iter().zip(&table.col_stats) {
            let col = col.rechunk();

            let col = if matches!(col.dtype(), DataType::Categorical(_, _)) {
                col.cast(&DataType::String).unwrap()
            } else {
                col
            };

            let col = if let DataType::Datetime(unit, tz) = col.dtype() {
                if *unit != TimeUnit::Nanoseconds {
                    col.cast(&DataType::Datetime(TimeUnit::Nanoseconds, tz.clone()))
                        .unwrap()
                } else {
                    col
                }
            } else {
                col
            };

            let col_is_hidden = table.label_time_col.as_deref() == Some(col.name().as_str())
                || table.seed_col.as_deref() == Some(col.name().as_str())
                || table.skip_cols.contains(col.name().as_str());
            if col_is_hidden {
                pbar.inc(col.len() as u64);
                continue;
            }

            let col_name = format!("{} of {}", col.name(), table.table_name.clone());
            let l = text_to_idx.len() as i32;
            let col_name_idx = *text_to_idx.entry(col_name.clone()).or_insert_with(|| {
                column_name_to_idx.push((col_name.clone(), l));
                l
            });

            if col.name() == table.pcol_name.as_deref().unwrap_or("") {
                pbar.inc(col.len() as u64);
                continue;
            }

            if table
                .fcol_name_to_ptable_name
                .contains_key(&col.name().to_string())
            {
                if matches!(col.dtype(), polars::datatypes::DataType::Datetime(_, _)) {
                    pbar.inc(col.len() as u64);
                    continue;
                }

                let ptable_name = table
                    .fcol_name_to_ptable_name
                    .get(&col.name().to_string())
                    .unwrap();
                let ptable_offset = *db_parent_offsets
                    .get(ptable_name.as_str())
                    .unwrap_or_else(|| {
                        dbg!(ptable_name.to_string());
                        dbg!(db_parent_offsets.keys());
                        panic!()
                    });
                let ptable_opt = table_map.get(&(ptable_name.to_string(), TableType::Db));
                let l = text_to_idx.len() as i32;
                let ptable_name_idx = *text_to_idx
                    .entry(ptable_name.to_string())
                    .or_insert_with(|| l);
                let ptcol_rechunked = ptable_opt
                    .and_then(|pt| {
                        pt.tcol_name
                            .as_deref()
                            .and_then(|c| pt.df.column(c).ok())
                            .map(|c| c.rechunk())
                    });
                let ptcol_dt = ptcol_rechunked.as_ref().and_then(|c| c.datetime().ok());
                for (r, val) in col.iter().enumerate() {
                    pbar.inc(1);
                    let parent_idxs = fk_parent_idxs(&val);
                    if parent_idxs.is_empty() {
                        continue;
                    }

                    let node_idx = i32::try_from(table.node_idx_offset + r as i64)
                        .expect("node index overflow");
                    let local_idx = (node_idx as i64 - base_num_nodes) as usize;
                    let node = node_vec.get_mut(local_idx).unwrap();
                    let timestamp = node.timestamp;

                    for pval in parent_idxs {
                        let pnode_idx = i32::try_from(ptable_offset + pval)
                            .expect("parent node index overflow");
                        node.f2p_nbr_idxs.push(pnode_idx);

                        let ptimestamp = if ptable_opt.is_some() {
                            ptcol_dt.and_then(|dt| dt.get(pval as usize)).map(|v| {
                                v.div_euclid(1_000_000_000)
                                    .clamp(i32::MIN as i64, i32::MAX as i64)
                                    as i32
                            })
                        } else {
                            let ts_us = timestamps_us[pnode_idx as usize];
                            if ts_us == i64::MIN {
                                None
                            } else {
                                Some(
                                    ts_us
                                        .div_euclid(1_000_000)
                                        .clamp(i32::MIN as i64, i32::MAX as i64)
                                        as i32,
                                )
                            }
                        };

                        let f2p_edge = Edge {
                            node_idx: pnode_idx,
                            table_name_idx: ptable_name_idx,
                            table_type: TableType::Db,
                            timestamp: ptimestamp,
                        };
                        node.f2p_edges.push(f2p_edge);

                        let p2f_edge = Edge {
                            node_idx,
                            table_name_idx,
                            table_type: table_type.clone(),
                            timestamp,
                        };
                        p2f_adj.adj[pnode_idx as usize].push(p2f_edge);
                        touched_parents.insert(pnode_idx as usize);
                    }
                }

                continue;
            }

            if let Some(mclf) = mclf_targets.get(&(table.table_name.clone(), col.name().to_string()))
            {
                for (r, val) in col.iter().enumerate() {
                    pbar.inc(1);
                    let Some(s) = anyvalue_to_class_str(&val) else {
                        continue;
                    };
                    let node_idx = i32::try_from(table.node_idx_offset + r as i64)
                        .expect("node index overflow");
                    let local_idx = (node_idx as i64 - base_num_nodes) as usize;
                    let node = &mut node_vec[local_idx];
                    node.is_task_node = table_type != &TableType::Db;
                    node.node_idx = node_idx;
                    node.table_name_idx = table_name_idx;

                    let (class_idx, text_idx) = match mclf.class_to_idx.get(&s) {
                        Some(&ci) => (ci, mclf.class_text_idxs[ci as usize]),
                        None => {
                            let l = text_to_idx.len() as i32;
                            let tidx = *text_to_idx.entry(s).or_insert_with(|| l);
                            (-1, tidx)
                        }
                    };
                    node.boolean_values.push(0.0);
                    node.number_values.push(0.0);
                    node.text_values.push(text_idx);
                    node.datetime_values.push(0.0);
                    node.sem_types.push(SemType::Text);
                    node.col_name_idxs.push(col_name_idx);
                    node.class_value_idx.push(class_idx);
                }
                continue;
            }

            for (r, val) in col.iter().enumerate() {
                pbar.inc(1);
                let node_idx =
                    i32::try_from(table.node_idx_offset + r as i64).expect("node index overflow");
                let local_idx = (node_idx as i64 - base_num_nodes) as usize;
                let node = &mut node_vec[local_idx];
                node.is_task_node = table_type != &TableType::Db;
                node.node_idx = node_idx;
                node.table_name_idx = table_name_idx;

                let val = match val {
                    AnyValue::Boolean(val) => AnyValue::Float64(if val { 1.0 } else { 0.0 }),
                    AnyValue::Int8(val) => AnyValue::Float64(val as f64),
                    AnyValue::Int16(val) => AnyValue::Float64(val as f64),
                    AnyValue::Int32(val) => AnyValue::Float64(val as f64),
                    AnyValue::Int64(val) => AnyValue::Float64(val as f64),
                    AnyValue::UInt8(val) => AnyValue::Float64(val as f64),
                    AnyValue::UInt16(val) => AnyValue::Float64(val as f64),
                    AnyValue::UInt32(val) => AnyValue::Float64(val as f64),
                    AnyValue::UInt64(val) => AnyValue::Float64(val as f64),
                    AnyValue::Float32(val) => AnyValue::Float64(val as f64),

                    AnyValue::Duration(val, _) => AnyValue::Float64(val as f64),
                    AnyValue::Binary(val) =>
                    {
                        #[allow(clippy::unnecessary_to_owned)]
                        AnyValue::String(&String::from_utf8_lossy(val).to_string())
                    }
                    _ => val,
                };
                match val {
                    AnyValue::Null => {}
                    AnyValue::Float64(val) => {
                        if !val.is_finite() {
                            continue;
                        }
                        let val_f32 = ((val - col_stat.mean) / col_stat.std) as f32;
                        if !val_f32.is_finite() {
                            continue;
                        }
                        node.boolean_values.push(0.0);
                        node.number_values.push(val_f32);
                        node.text_values.push(0);
                        node.datetime_values.push(0.0);
                        node.sem_types.push(SemType::Number);
                        node.col_name_idxs.push(col_name_idx);
                        node.class_value_idx.push(-1);
                    }
                    AnyValue::Datetime(val, unit, _) => {
                        assert!(unit == TimeUnit::Nanoseconds);
                        let val_f32 = ((val as f64 - dt_mean) / dt_std) as f32;
                        if !val_f32.is_finite() {
                            continue;
                        }
                        node.boolean_values.push(0.0);
                        node.number_values.push(0.0);
                        node.text_values.push(0);
                        node.datetime_values.push(val_f32);
                        node.sem_types.push(SemType::DateTime);
                        node.col_name_idxs.push(col_name_idx);
                        node.class_value_idx.push(-1);
                    }

                    AnyValue::String(val) => {
                        let l = text_to_idx.len() as i32;
                        let text_idx = *text_to_idx.entry(val.to_string()).or_insert_with(|| l);
                        node.boolean_values.push(0.0);
                        node.number_values.push(0.0);
                        node.text_values.push(text_idx);
                        node.datetime_values.push(0.0);
                        node.sem_types.push(SemType::Text);
                        node.col_name_idxs.push(col_name_idx);
                        node.class_value_idx.push(text_idx);
                    }
                    AnyValue::List(_) | AnyValue::StringOwned(_) => {
                        let s = val.to_string();
                        let l = text_to_idx.len() as i32;
                        let text_idx = *text_to_idx.entry(s).or_insert_with(|| l);
                        node.boolean_values.push(0.0);
                        node.number_values.push(0.0);
                        node.text_values.push(text_idx);
                        node.datetime_values.push(0.0);
                        node.sem_types.push(SemType::Text);
                        node.col_name_idxs.push(col_name_idx);
                        node.class_value_idx.push(text_idx);
                    }
                    _ => {
                        dbg!(&table.table_name);
                        dbg!(col.name());
                        dbg!(val);
                        panic!()
                    }
                }
            }
        }
    }
    pbar.finish();
    println!("done in {:?}.", tic.elapsed());

    let pre_path = format!("{}/{}", cli.out_dir, name);
    fs::create_dir_all(Path::new(&pre_path)).unwrap();

    println!("writing out text...");
    let tic = Instant::now();
    let mut text_vec = vec![String::new(); text_to_idx.len()];
    for (k, v) in text_to_idx {
        text_vec[v as usize] = k;
    }
    let num_text_strings = text_vec.len();
    let file = fs::File::create(format!("{}/text.json", pre_path)).unwrap();
    let mut writer = BufWriter::new(file);
    serde_json::to_writer(&mut writer, &text_vec).unwrap();

    let column_index: HashMap<String, i32> = column_name_to_idx.into_iter().collect();
    let file = fs::File::create(format!("{}/column_index.json", pre_path)).unwrap();
    let mut writer = BufWriter::new(file);
    serde_json::to_writer(&mut writer, &column_index).unwrap();
    println!("done in {:?}.", tic.elapsed());

    println!("writing out table info...");
    let tic = Instant::now();
    let mut table_info_map: HashMap<String, TableInfo> = HashMap::new();
    if let Some(ref bp) = base_pre {
        for (k, v) in &bp.table_info {
            table_info_map.insert(
                k.clone(),
                TableInfo {
                    node_idx_offset: v.node_idx_offset,
                    num_nodes: v.num_nodes,
                },
            );
        }
    }
    for (table_key, table) in &table_map {
        let key = format!("{}:{:?}", table_key.0, table_key.1);
        table_info_map.insert(
            key,
            TableInfo {
                node_idx_offset: i32::try_from(table.node_idx_offset)
                    .expect("node_idx_offset overflows i32"),
                num_nodes: i32::try_from(table.df.height()).expect("num_nodes overflows i32"),
            },
        );
    }

    let file = fs::File::create(format!("{}/table_info.json", pre_path)).unwrap();
    let mut writer = BufWriter::new(file);
    serde_json::to_writer(&mut writer, &table_info_map).unwrap();
    println!("done in {:?}.", tic.elapsed());

    let tic = Instant::now();
    let pbar = ProgressBar::new(node_vec.len() as u64).with_style(
        ProgressStyle::default_bar()
            .template(PBAR_TEMPLATE)
            .unwrap(),
    );

    println!("writing out nodes...");
    let nodes_out_path = format!("{}/nodes.rkyv", pre_path);
    let mut offsets: Vec<i64>;
    let mut writer = if let Some(ref bp) = base_pre {
        offsets = bp.offsets.clone();
        let mut src = BufReader::new(fs::File::open(bp.dir.join("nodes.rkyv")).unwrap());
        let mut w = BufWriter::new(fs::File::create(&nodes_out_path).unwrap());
        let copied = std::io::copy(&mut src, &mut w).unwrap() as i64;
        assert_eq!(copied, *offsets.last().unwrap());
        w
    } else {
        offsets = vec![0];
        BufWriter::new(fs::File::create(&nodes_out_path).unwrap())
    };
    let mut max_f2p_nbrs: usize = base_pre.as_ref().map(|b| b.max_f2p_nbrs).unwrap_or(0);
    for node in node_vec {
        max_f2p_nbrs = max_f2p_nbrs.max(node.f2p_nbr_idxs.len());
        let bytes = rkyv::to_bytes::<Error>(&node).unwrap();
        writer.write_all(&bytes).unwrap();
        offsets.push(writer.stream_position().unwrap() as i64);
        pbar.inc(1);
    }
    writer.flush().unwrap();
    pbar.finish();

    println!("writing out offsets...");
    let file = fs::File::create(format!("{}/offsets.rkyv", pre_path)).unwrap();
    let mut writer = BufWriter::new(file);
    let bytes = rkyv::to_bytes::<Error>(&Offsets { offsets }).unwrap();
    writer.write_all(&bytes).unwrap();

    let has_explicit_label_times = !label_time_tables.is_empty();
    println!("sorting p2f edges by timestamp...");
    let tic_sort = Instant::now();
    if base_pre.is_some() {
        for &p in &touched_parents {
            let edges = &mut p2f_adj.adj[p];
            if has_explicit_label_times {
                edges.sort_by_key(|edge| {
                    let i = edge.node_idx as usize;
                    (label_times_us[i], node_is_same_horizon[i])
                });
            } else {
                edges.sort_by_key(|edge| {
                    let i = edge.node_idx as usize;
                    (timestamps_us[i], node_is_same_horizon[i])
                });
            }
        }
    } else {
        for edges in &mut p2f_adj.adj {
            if has_explicit_label_times {
                edges.sort_by_key(|edge| {
                    let i = edge.node_idx as usize;
                    (label_times_us[i], node_is_same_horizon[i])
                });
            } else {
                edges.sort_by_key(|edge| {
                    let i = edge.node_idx as usize;
                    (timestamps_us[i], node_is_same_horizon[i])
                });
            }
        }
    }
    println!("sorted p2f edges in {:?}", tic_sort.elapsed());

    println!("writing out p2f_adj...");
    let file = fs::File::create(format!("{}/p2f_adj.rkyv", pre_path)).unwrap();
    let mut writer = BufWriter::new(file);
    let bytes = rkyv::to_bytes::<Error>(&p2f_adj).unwrap();
    writer.write_all(&bytes).unwrap();

    {
        let file = fs::File::create(format!("{}/timestamps_us.bin", pre_path)).unwrap();
        let mut writer = BufWriter::new(file);
        for &v in &timestamps_us {
            writer.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    if has_explicit_label_times {
        let file = fs::File::create(format!("{}/label_times_us.bin", pre_path)).unwrap();
        let mut writer = BufWriter::new(file);
        for &v in &label_times_us {
            writer.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    if has_node_seeds {
        let file = fs::File::create(format!("{}/node_seeds.bin", pre_path)).unwrap();
        let mut writer = BufWriter::new(file);
        for &v in &node_seeds {
            writer.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    println!("done in {:?}.", tic.elapsed());

    let source = cli
        .source
        .unwrap_or_else(|| dataset_dir.display().to_string());
    let meta = serde_json::json!({
        "name": name,
        "format_version": PRE_FORMAT_VERSION,
        "source": source,
        "num_db_tables": num_db_tables,
        "num_task_tables": num_task_tables,
        "num_nodes": num_rows_sum,
        "num_text_strings": num_text_strings,
        "max_f2p_nbrs": max_f2p_nbrs,
        "dt_mean": dt_mean,
        "dt_std": dt_std,
        "dt_cnt": dt_cnt,
        "label_time_tables": label_time_tables,
        "tasks": tasks_meta,
        "files": {
            "nodes": "nodes.rkyv",
            "offsets": "offsets.rkyv",
            "p2f_adj": "p2f_adj.rkyv",
            "table_info": "table_info.json",
            "column_index": "column_index.json",
            "text": "text.json",
        },
    });
    let file = fs::File::create(format!("{}/meta.json", pre_path)).unwrap();
    serde_json::to_writer_pretty(BufWriter::new(file), &meta).unwrap();
}
